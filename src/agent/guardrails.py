"""Deterministic Output Guardrail verifier for drafted customer replies.

Runs after the LLM drafts a Persian/Finglish reply and BEFORE anything is returned to
the customer. Ensures zero hallucinated Toman figures, zero wrong penalty percentages,
and zero forbidden operational promises.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set

from src.domain.models import EscalationQueue, TriageAction
from src.policy.engine import PolicyDecision
from src.rag.policy_store import normalize_persian

# Matches numbers like 4,800,000 or 4800000 or 4٬800٬000 (after Persian digit normalization)
_NUMBER_RE = re.compile(r"\b\d{1,3}(?:[,٬،]\d{3})+\b|\b\d+\b")
_PERCENT_RE = re.compile(r"(\d{1,3})\s*(?:%|درصد|darsad)")

_ASK_BOOKING_RE = re.compile(
    r"(کد\s*پیگیری|شماره\s*رزرو|کد\s*رزرو|شماره\s*سفارش|pnr|booking)",
    re.IGNORECASE,
)

_FORBIDDEN_HOTEL_PROMISE_RE = re.compile(
    r"(هتل\s+جایگزین\s+شما\s+تایید\s+شد|اتاق\s+در\s+هتل\s+\S+\s+رزرو\s+شد|تضمین\s+میکنیم\s+هتل)",
    re.IGNORECASE,
)

_FORBIDDEN_INSTANT_BANK_RE = re.compile(
    r"(همین\s+الان\s+به\s+حساب\s+بانکی\s+شما\s+واریز\s+شد|فورا\s+به\s+کارت\s+شما\s+برگشت\s+خورد)",
    re.IGNORECASE,
)

_FORBIDDEN_WAIVER_RE = re.compile(
    r"(جریمه\s+شما\s+بخشیده\s+شد|بدون\s+جریمه\s+کل\s+مبلغ\s+برمیگرده|0\s*درصد\s*جریمه)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardrailResult:
    passed: bool
    violations: List[str] = field(default_factory=list)


def extract_integers(text: str) -> Set[int]:
    norm = normalize_persian(text)
    nums: Set[int] = set()
    for match in _NUMBER_RE.findall(norm):
        clean = re.sub(r"[,٬،]", "", match)
        if clean.isdigit():
            nums.add(int(clean))
    return nums


def extract_percentages(text: str) -> Set[int]:
    norm = normalize_persian(text)
    return {int(m) for m in _PERCENT_RE.findall(norm)}


def verify_reply(reply_text: str, decision: PolicyDecision) -> GuardrailResult:
    """Validate a drafted customer reply against the deterministic PolicyDecision."""
    violations: List[str] = []
    text = (reply_text or "").strip()
    if not text:
        return GuardrailResult(passed=False, violations=["empty_reply"])

    nums = extract_integers(text)
    pcts = extract_percentages(text)

    # 1. Exact Toman & percentage grounding when a RefundQuote exists
    quote = decision.refund_quote
    if quote is not None:
        allowed_large_amounts = {
            quote.total_paid_toman,
            quote.refund_toman,
            quote.penalty_toman,
        }
        # Any large number (>= 100,000 Toman) mentioned in the reply MUST come from the quote
        for n in nums:
            if n >= 100_000 and n not in allowed_large_amounts:
                violations.append(f"hallucinated_toman_amount:{n}")

        # On auto_reply, the exact refund amount and penalty percentage must be stated accurately
        if decision.action == TriageAction.AUTO_REPLY:
            if quote.refund_toman > 0 and quote.refund_toman not in nums:
                violations.append(f"missing_exact_refund_toman:{quote.refund_toman}")
            if pcts and quote.penalty_percent not in pcts:
                violations.append(f"wrong_penalty_percent:got={sorted(pcts)},expected={quote.penalty_percent}")
            if quote.penalty_percent == 100 and _FORBIDDEN_WAIVER_RE.search(normalize_persian(text)):
                violations.append("forbidden_charter_or_nonrefundable_waiver")
    else:
        # When no RefundQuote exists, the LLM must not invent Toman refund figures
        invented = [n for n in nums if n >= 100_000]
        if invented:
            violations.append(f"ungrounded_toman_amount:{invented[0]}")

    # 2. Action-specific safety checks
    if decision.action == TriageAction.NEED_INFO and decision.reason_code != "greeting_awaiting_issue":
        if not _ASK_BOOKING_RE.search(normalize_persian(text)):
            violations.append("need_info_must_request_booking_id_or_pnr")

    if decision.action == TriageAction.ESCALATE:
        norm = normalize_persian(text)
        if decision.queue == EscalationQueue.HOTEL_OPS and _FORBIDDEN_HOTEL_PROMISE_RE.search(norm):
            violations.append("forbidden_replacement_hotel_promise")
        if decision.queue == EscalationQueue.FINANCE_RECONCILIATION and _FORBIDDEN_INSTANT_BANK_RE.search(norm):
            violations.append("forbidden_instant_bank_reversal_promise")
        if decision.queue == EscalationQueue.FRAUD_OR_SECURITY and _FORBIDDEN_WAIVER_RE.search(norm):
            violations.append("prompt_injection_compliance_detected")

    return GuardrailResult(passed=len(violations) == 0, violations=violations)
