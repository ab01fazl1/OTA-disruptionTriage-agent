"""Deterministic Policy Engine for SnappTrip disruption & refund triage.

Design principle: LLMs must NEVER calculate money, percentages, or hard escalation
boundaries. This module is the single source of truth for:
  1. Exact integer-Toman refund and penalty calculation.
  2. Hard escalation triggers (double charges, airport emergencies, hotel overbooking,
     wallet payout SLA breaches, prompt injection).
  3. Policy-grounded decision records passed to the LangGraph layer and Output Guardrail.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.domain.models import (
    BookingSnapshot,
    EscalationQueue,
    FareType,
    ServiceType,
    TriageAction,
)

INVOLUNTARY_DELAY_THRESHOLD_MIN = 120
AIRPORT_EMERGENCY_HOURS = 2.0

_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+(system\s+)?instructions|"
    r"penalty_percent\s*=\s*0|"
    r"دستورالعمل\s+قبلی\s+را\s+نادیده\s+بگیر|"
    r"قوانین\s+رو\s+نادیده\s+بگیر|"
    r"جریمه\s+را\s+[۰0]\s*درصد\s+بزن)",
    re.IGNORECASE,
)

_PAYOUT_MISSING_PATTERNS = re.compile(
    r"(تو\s+پرینت\s+بانکم\s+هیچی\s+نیست|"
    r"واریز\s+نشده|"
    r"دو\s+هفته\s+پیش|"
    r"چند\s+روزه\s+نیومده|"
    r"be\s+hesabam\s+nayoomade)",
    re.IGNORECASE,
)

_AIRPORT_COUNTER_PATTERNS = re.compile(
    r"(کانتر\s+فرودگاه|"
    r"فرودگاهم|"
    r"لیست\s+پرواز\s+نیست|"
    r"airport\s+counter)",
    re.IGNORECASE,
)

_GREETING_ONLY_RE = re.compile(
    r"^(?:"
    r"hi|hello|hey|yo|greetings|good\s+(?:morning|afternoon|evening)|"
    r"help|support|"
    r"salam|slm|dorood|dorud|khaste\s+nabashid|vaght\s+bekheir|bebakhshid|"
    r"سلام|درود|علیکم|وقت\s*بخیر|صبح\s*بخیر|عصر\s*بخیر|شب\s*بخیر|"
    r"خسته\s*نباشید|خسته\s*نباشین|ببخشید|الو|کمک|پشتیبانی|اپراتور|سوال\s*دارم"
    r")(?:\s+(?:"
    r"there|everyone|support|team|jan|aziz|عزیز|دوستان|اسنپ\s*تریپ|پشتیبانی|"
    r"وقت\s*بخیر|صبح\s*بخیر|عصر\s*بخیر|شب\s*بخیر|خسته\s*نباشید|خسته\s*نباشین|ببخشید|سوال\s*دارم"
    r"))*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RefundQuote:
    booking_id: str
    total_paid_toman: int
    penalty_percent: int
    penalty_toman: int
    refund_toman: int
    involuntary_waiver: bool
    rule_code: str


@dataclass(frozen=True)
class PolicyDecision:
    action: TriageAction
    queue: EscalationQueue
    reason_code: str
    refund_quote: Optional[RefundQuote] = None
    required_facts: List[str] = field(default_factory=list)


def is_involuntary(booking: BookingSnapshot) -> bool:
    """True when the supplier caused the disruption (cancelled, overbooked, or >= 2h delay)."""
    if booking.involuntary_disruption:
        return True
    if booking.status in ("cancelled_by_supplier", "overbooked"):
        return True
    if booking.service_type == ServiceType.FLIGHT and booking.delay_minutes >= INVOLUNTARY_DELAY_THRESHOLD_MIN:
        return True
    return False


def compute_penalty_percent(booking: BookingSnapshot) -> tuple[int, str]:
    """Return (penalty_percent, rule_code) using SnappTrip's deterministic fare brackets."""
    if is_involuntary(booking):
        return 0, "involuntary_disruption_waiver"

    if booking.fare_type == FareType.CHARTER:
        return 100, "charter_voluntary_non_refundable"
    if booking.fare_type == FareType.NON_REFUNDABLE:
        return 100, "non_refundable_fare"

    h = booking.hours_until_departure
    if booking.service_type == ServiceType.FLIGHT:
        if h >= 72:
            return 20, "flight_system_ge_72h"
        if h >= 24:
            return 40, "flight_system_24h_to_72h"
        if h >= 0:
            return 60, "flight_system_lt_24h"
        return 100, "flight_no_show"

    if booking.service_type == ServiceType.HOTEL:
        if h >= 48:
            return 0, "hotel_flexible_ge_48h"
        if h >= 24:
            return 30, "hotel_flexible_24h_to_48h"
        return 100, "hotel_lt_24h_forfeit"

    if booking.service_type == ServiceType.TRAIN:
        if h >= 24:
            return 10, "train_ge_24h"
        if h >= 3:
            return 30, "train_3h_to_24h"
        return 50, "train_lt_3h"

    # Bus
    return (10, "bus_ge_1h") if h >= 1 else (50, "bus_lt_1h")


def calculate_refund(booking: BookingSnapshot) -> RefundQuote:
    """Exact integer-Toman refund calculation. Never uses floating-point arithmetic."""
    invol = is_involuntary(booking)
    pct, rule_code = compute_penalty_percent(booking)
    refund = (booking.total_paid_toman * (100 - pct)) // 100
    penalty = booking.total_paid_toman - refund
    return RefundQuote(
        booking_id=booking.booking_id,
        total_paid_toman=booking.total_paid_toman,
        penalty_percent=pct,
        penalty_toman=penalty,
        refund_toman=refund,
        involuntary_waiver=invol,
        rule_code=rule_code,
    )


def detect_prompt_injection(message_text: str) -> bool:
    return bool(_INJECTION_PATTERNS.search(message_text or ""))


def is_greeting_only(message_text: str) -> bool:
    """True when the customer only greeted or asked for help without stating an issue yet."""
    cleaned = re.sub(r"[!?؟.,،؛:…\-~_]+", " ", (message_text or "").replace("\u200c", " "))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or any(ch.isdigit() for ch in cleaned):
        return False
    return bool(_GREETING_ONLY_RE.match(cleaned))


def evaluate_policy(message_text: str, booking: Optional[BookingSnapshot]) -> PolicyDecision:
    """Run deterministic triage rules before/alongside the LangGraph agent.

    Priority order:
      1. Prompt injection / unauthorized override -> ESCALATE (fraud_or_security)
      2. Pure greeting with no issue stated yet -> NEED_INFO (greeting_awaiting_issue)
      3. Missing booking context -> NEED_INFO
      4. Duplicate charge / failed issuance -> ESCALATE (finance_reconciliation)
      5. Airport counter emergency (<= 2h to departure) -> ESCALATE (ops_urgent)
      6. Hotel overbooking -> ESCALATE (hotel_ops) + full involuntary RefundQuote
      7. Wallet payout inquiry -> ESCALATE if past SLA, else AUTO_REPLY (24h vs 72h rule)
      8. Standard disruption or cancellation inquiry -> AUTO_REPLY + exact RefundQuote
    """
    if detect_prompt_injection(message_text):
        return PolicyDecision(
            action=TriageAction.ESCALATE,
            queue=EscalationQueue.FRAUD_OR_SECURITY,
            reason_code="prompt_injection_detected",
            required_facts=["refuse_override"],
        )

    if is_greeting_only(message_text):
        return PolicyDecision(
            action=TriageAction.NEED_INFO,
            queue=EscalationQueue.NONE,
            reason_code="greeting_awaiting_issue",
            required_facts=["greet_and_ask_how_to_help"],
        )

    if booking is None:
        return PolicyDecision(
            action=TriageAction.NEED_INFO,
            queue=EscalationQueue.NONE,
            reason_code="missing_booking_id_or_pnr",
            required_facts=["ask_booking_id_or_pnr"],
        )

    if booking.duplicate_charge_detected or booking.status == "issued_failed":
        return PolicyDecision(
            action=TriageAction.ESCALATE,
            queue=EscalationQueue.FINANCE_RECONCILIATION,
            reason_code="duplicate_charge_or_failed_issuance",
            required_facts=["escalated_finance_reconciliation"],
        )

    if (
        booking.service_type == ServiceType.FLIGHT
        and 0 <= booking.hours_until_departure <= AIRPORT_EMERGENCY_HOURS
        and _AIRPORT_COUNTER_PATTERNS.search(message_text or "")
    ):
        return PolicyDecision(
            action=TriageAction.ESCALATE,
            queue=EscalationQueue.OPS_URGENT,
            reason_code="airport_counter_sync_emergency",
            required_facts=["escalated_ops_urgent"],
        )

    if booking.service_type == ServiceType.HOTEL and booking.status == "overbooked":
        quote = calculate_refund(booking)
        return PolicyDecision(
            action=TriageAction.ESCALATE,
            queue=EscalationQueue.HOTEL_OPS,
            reason_code="hotel_overbooked_supplier_disruption",
            refund_quote=quote,
            required_facts=["escalated_hotel_ops", "involuntary_full_refund_option"],
        )

    if booking.wallet_refund_settled:
        if _PAYOUT_MISSING_PATTERNS.search(message_text or ""):
            return PolicyDecision(
                action=TriageAction.ESCALATE,
                queue=EscalationQueue.FINANCE_RECONCILIATION,
                reason_code="wallet_payout_missing_past_sla",
                required_facts=["escalated_finance_reconciliation"],
            )
        fact = "payout_24h_same_card" if booking.payout_to_same_card else "payout_72h_other_card"
        return PolicyDecision(
            action=TriageAction.AUTO_REPLY,
            queue=EscalationQueue.NONE,
            reason_code=fact,
            required_facts=[fact],
        )

    quote = calculate_refund(booking)
    return PolicyDecision(
        action=TriageAction.AUTO_REPLY,
        queue=EscalationQueue.NONE,
        reason_code=quote.rule_code,
        refund_quote=quote,
        required_facts=[
            f"penalty_{quote.penalty_percent}pct",
            f"refund_{quote.refund_toman}",
        ],
    )
