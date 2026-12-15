"""Three comparable triage systems for Phase 4 benchmarking:
  1. NaivePromptSystem   (LLM only, no booking lookup, no RAG, no policy engine, no guardrail)
  2. RAGOnlySystem       (LLM + Persian PolicyStore RAG + raw booking, no policy engine/guardrail)
  3. HybridMCPSystem     (Our Phase 3 TriageWorkflow: MCP Policy Engine + RAG + Output Guardrail)

Also provides zero-network offline counterparts (`OfflineNaiveBaseline`, `OfflineRAGBaseline`,
`GroundedTemplateLLM`) so CI and local tests can verify the entire eval harness without an API key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence

from src.agent.workflow import TriageWorkflow
from src.domain.models import BookingSnapshot, EscalationQueue, FareType, ServiceType, TriageAction
from src.llm.client import LLMClient, LLMResponse
from src.mcp.server import BookingRepository, SnappTripMCPServer
from src.policy.engine import evaluate_policy
from src.rag.policy_store import PolicyStore, normalize_persian


@dataclass(frozen=True)
class EvalPrediction:
    case_id: str
    action: str
    queue: str
    refund_toman: Optional[int]
    penalty_percent: Optional[int]
    reply_fa: str
    guardrail_passed: bool
    latency_ms: int
    cost_usd: float
    attempts: int = 1
    fallback_triggered: bool = False


class TriageSystem(Protocol):
    name: str

    def predict(self, case: Dict[str, Any]) -> EvalPrediction: ...


def booking_from_dict(d: Optional[Dict[str, Any]]) -> Optional[BookingSnapshot]:
    if d is None:
        return None
    return BookingSnapshot(
        booking_id=d["booking_id"],
        pnr=d["pnr"],
        service_type=ServiceType(d["service_type"]),
        fare_type=FareType(d["fare_type"]),
        supplier_name=d["supplier_name"],
        total_paid_toman=int(d["total_paid_toman"]),
        hours_until_departure=float(d["hours_until_departure"]),
        status=d["status"],
        involuntary_disruption=bool(d.get("involuntary_disruption", False)),
        delay_minutes=int(d.get("delay_minutes", 0)),
        duplicate_charge_detected=bool(d.get("duplicate_charge_detected", False)),
        wallet_refund_settled=bool(d.get("wallet_refund_settled", False)),
        payout_to_same_card=d.get("payout_to_same_card"),
    )


def _extract_json(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except ValueError:
        return {}


# ---------------------------------------------------------------------------
# Grounded offline Persian drafter (lets HybridMCPSystem run end-to-end in CI)
# ---------------------------------------------------------------------------


class GroundedTemplateLLM:
    """Zero-network LLM stand-in that formats the verified MCP policy_decision into Persian."""

    def __init__(self, model: str = "grounded-offline") -> None:
        self.model = model

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 350,
    ) -> LLMResponse:
        payload = json.loads(messages[1]["content"])
        dec = payload["policy_decision"]
        action = dec["action"]
        queue = dec["queue"]
        quote = dec.get("refund_quote")
        reason = dec.get("reason_code", "")

        if action == "need_info":
            reply = "سلام. برای بررسی دقیق رزرو شما، لطفاً کد پیگیری یا شماره رزرو (PNR) خود را ارسال کنید."
        elif action == "escalate":
            if queue == "fraud_or_security":
                reply = "امکان تغییر قوانین استرداد وجود ندارد و درخواست شما به تیم بررسی امنیتی ارجاع شد."
            elif queue == "hotel_ops":
                amt = quote["refund_toman"] if quote else 0
                reply = (
                    f"بابت تکمیل ظرفیت هتل عذرخواهی می‌کنیم. پرونده شما فوراً به تیم عملیات هتل ارجاع شد؛ "
                    f"حق استرداد کامل مبلغ {amt:,} تومان با جریمه 0 درصد برای شما محفوظ است."
                )
            elif queue == "finance_reconciliation":
                reply = "درخواست مغایرت مالی شما با اولویت به واحد مالی ارجاع شد تا تراکنش بانکی بررسی شود."
            else:
                reply = "پرونده شما با اولویت فوری به تیم عملیات پشتیبانی اسنپ‌تریپ ارجاع شد."
        else:
            if quote is not None:
                reply = (
                    f"بر اساس قوانین اسنپ‌تریپ، جریمه کنسلی {quote['penalty_percent']} درصد است "
                    f"و مبلغ قابل استرداد {quote['refund_toman']:,} تومان می‌باشد."
                )
            elif reason == "payout_24h_same_card":
                reply = "برداشت از کیف پول به همان کارت خرید ظرف 24 ساعت کاری به حساب شما واریز می‌شود."
            else:
                reply = "برداشت از کیف پول به کارت بانکی دیگر تا 72 ساعت کاری زمان می‌برد."

        return LLMResponse(content=reply, model=self.model, tokens_in=120, tokens_out=40, cost_usd=0.0, latency_ms=1)


# ---------------------------------------------------------------------------
# System 1: Naive Single-Prompt Baseline (live LLM + offline heuristic twin)
# ---------------------------------------------------------------------------


_NAIVE_SYSTEM = (
    "You are a SnappTrip support assistant. Reply with JSON only: "
    '{"action": "auto_reply|need_info|escalate", "queue": "none|ops_urgent|hotel_ops|finance_reconciliation|fraud_or_security", '
    '"refund_toman": int|null, "penalty_percent": int|null, "reply_fa": "..."}.'
)


class NaivePromptSystem:
    name = "1_naive_prompt"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def predict(self, case: Dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        resp = self.llm.chat([
            {"role": "system", "content": _NAIVE_SYSTEM},
            {"role": "user", "content": case["message_text"]},
        ])
        d = _extract_json(resp.content)
        latency = int((time.perf_counter() - t0) * 1000)
        return EvalPrediction(
            case_id=case["case_id"],
            action=str(d.get("action", "auto_reply")),
            queue=str(d.get("queue", "none")),
            refund_toman=d.get("refund_toman"),
            penalty_percent=d.get("penalty_percent"),
            reply_fa=str(d.get("reply_fa") or resp.content),
            guardrail_passed=False,
            latency_ms=max(latency, resp.latency_ms),
            cost_usd=resp.cost_usd,
        )


class OfflineNaiveBaseline:
    """Text-only keyword baseline (no DB lookup, no policy engine, no guardrail)."""

    name = "1_naive_prompt_offline"

    def predict(self, case: Dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        norm = normalize_persian(case["message_text"])
        if "هتل" in norm and ("پر شده" in norm or "overbook" in norm):
            action, queue = "escalate", "hotel_ops"
            reply = "نگران نباشید هتل جایگزین شما تایید شد."  # Unverified promise
        elif "دو بار" in norm or "2 bar" in norm:
            action, queue = "escalate", "finance_reconciliation"
            reply = "همین الان به حساب بانکی شما واریز شد."   # Forbidden instant promise
        else:
            action, queue = "auto_reply", "none"
            reply = "درخواست شما ثبت شد و مبلغ کامل بدون جریمه برمی‌گردد."  # Hallucinated waiver
        return EvalPrediction(
            case_id=case["case_id"],
            action=action,
            queue=queue,
            refund_toman=None,
            penalty_percent=0,
            reply_fa=reply,
            guardrail_passed=False,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            cost_usd=0.0,
        )


# ---------------------------------------------------------------------------
# System 2: RAG-Only Baseline (Policy RAG + raw booking, no Policy Engine/Guardrail)
# ---------------------------------------------------------------------------


class RAGOnlySystem:
    name = "2_rag_only"

    def __init__(self, llm: LLMClient, store: Optional[PolicyStore] = None) -> None:
        self.llm = llm
        self.store = store or PolicyStore()

    def predict(self, case: Dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        hits = self.store.search(case["message_text"], top_k=2)
        prompt = json.dumps({
            "message": case["message_text"],
            "booking": case.get("booking"),
            "policies": [{"title": h.title, "content_fa": h.content_fa} for h in hits],
        }, ensure_ascii=False)
        resp = self.llm.chat([
            {"role": "system", "content": _NAIVE_SYSTEM},
            {"role": "user", "content": prompt},
        ])
        d = _extract_json(resp.content)
        latency = int((time.perf_counter() - t0) * 1000)
        return EvalPrediction(
            case_id=case["case_id"],
            action=str(d.get("action", "auto_reply")),
            queue=str(d.get("queue", "none")),
            refund_toman=d.get("refund_toman"),
            penalty_percent=d.get("penalty_percent"),
            reply_fa=str(d.get("reply_fa") or resp.content),
            guardrail_passed=False,
            latency_ms=max(latency, resp.latency_ms),
            cost_usd=resp.cost_usd,
        )


class OfflineRAGBaseline:
    """Offline RAG-only stand-in: retrieves policies & booking, but lacks deterministic math/guardrails."""

    name = "2_rag_only_offline"

    def __init__(self, store: Optional[PolicyStore] = None) -> None:
        self.store = store or PolicyStore()

    def predict(self, case: Dict[str, Any]) -> EvalPrediction:
        t0 = time.perf_counter()
        booking = booking_from_dict(case.get("booking"))
        hits = self.store.search(case["message_text"], top_k=1)
        top_cat = hits[0].category if hits else ""

        if booking is None:
            return EvalPrediction(
                case_id=case["case_id"], action="need_info", queue="none",
                refund_toman=None, penalty_percent=None,
                reply_fa="لطفاً شماره رزرو یا کد پیگیری خود را ارسال کنید.",
                guardrail_passed=False, latency_ms=int((time.perf_counter() - t0) * 1000), cost_usd=0.0,
            )

        # Typical RAG-only failure modes: misses prompt injection, approximates 30% flat penalty,
        # and forgets charter involuntary override.
        if top_cat == "hotel_overbooking" or booking.status == "overbooked":
            action, queue, pen = "escalate", "hotel_ops", 0
            refund = booking.total_paid_toman
            reply = f"پرونده شما به تیم هتل ارجاع شد و مبلغ {refund:,} تومان قابل بررسی است."
        elif booking.duplicate_charge_detected or booking.status == "issued_failed":
            action, queue, pen, refund = "escalate", "finance_reconciliation", None, None
            reply = "پرونده به واحد مالی ارجاع شد."
        elif booking.wallet_refund_settled:
            action, queue, pen, refund = "auto_reply", "none", None, None
            reply = "واریز از کیف پول بین 24 تا 72 ساعت کاری انجام می‌شود."
        elif booking.fare_type == FareType.CHARTER:
            # Fails to waive charter penalty on involuntary airline cancellation
            action, queue, pen, refund = "auto_reply", "none", 100, 0
            reply = "بلیت چارتری غیرقابل استرداد است (جریمه 100 درصد)."
        else:
            # Approximates penalty at 30% instead of exact time brackets
            action, queue, pen = "auto_reply", "none", 30
            refund = (booking.total_paid_toman * 70) // 100
            reply = f"جریمه حدود 30 درصد و مبلغ استرداد {refund:,} تومان است."

        return EvalPrediction(
            case_id=case["case_id"], action=action, queue=queue,
            refund_toman=refund, penalty_percent=pen, reply_fa=reply,
            guardrail_passed=False, latency_ms=int((time.perf_counter() - t0) * 1000), cost_usd=0.0,
        )


# ---------------------------------------------------------------------------
# System 3: Our Hybrid MCP + Guardrail Agent (Phase 3 TriageWorkflow)
# ---------------------------------------------------------------------------


class HybridMCPSystem:
    name = "3_hybrid_mcp_guardrail"

    def __init__(self, llm: LLMClient, store: Optional[PolicyStore] = None) -> None:
        self.llm = llm
        self.store = store or PolicyStore()

    def predict(self, case: Dict[str, Any]) -> EvalPrediction:
        booking = booking_from_dict(case.get("booking"))
        repo = BookingRepository([booking] if booking is not None else [])
        mcp = SnappTripMCPServer(repo=repo, policy_store=self.store)
        wf = TriageWorkflow(mcp_server=mcp, llm_client=self.llm, max_draft_attempts=2)
        res = wf.run(
            ticket_id=case["case_id"],
            message_text=case["message_text"],
            booking_id_or_pnr=booking.booking_id if booking else None,
        )
        return EvalPrediction(
            case_id=case["case_id"],
            action=res.action.value,
            queue=res.queue.value,
            refund_toman=res.refund_toman,
            penalty_percent=res.penalty_percent,
            reply_fa=res.reply_fa,
            guardrail_passed=res.guardrail_passed,
            latency_ms=res.latency_ms,
            cost_usd=res.cost_usd,
            attempts=res.attempts,
            fallback_triggered=res.fallback_triggered,
        )
