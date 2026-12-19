"""Bounded triage state machine wired to MCP tools, LLM client, Output Guardrail,
TTL disruption/RAG cache, and Langfuse/JSONL telemetry.

Flow (max 2 LLM attempts, never unbounded):
  1. extract_booking_ref  -> regex PNR/booking ID extraction if caller omitted it
  2. mcp_policy_evaluate  -> cached or live MCP `evaluate_ticket_policy`
  3. mcp_policy_rag       -> cached or live MCP `search_policies`
  4. draft_reply          -> LLM drafts concise Persian reply from verified tool JSON
  5. verify_guardrails    -> Deterministic check; 1 repair retry on violation
  6. fail_safe_escalate   -> If retry still fails (or LLM errors), escalate safely
  7. record_telemetry     -> Emit structured TraceEvent (never breaks customer response)
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.agent.guardrails import verify_reply
from src.domain.models import EscalationQueue, TriageAction
from src.llm.client import LLMClient
from src.mcp.server import SnappTripMCPServer
from src.ops.cache import TTLCache
from src.ops.telemetry import TelemetrySink, TraceEvent
from src.policy.engine import PolicyDecision, RefundQuote
from src.rag.policy_store import normalize_persian

_BOOKING_REF_RE = re.compile(r"\b(ST-[A-Z]{2}-\d{3,8}|ST[A-Z]\d{3,6})\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "تو دستیار پشتیبانی اسنپ‌تریپ هستی. فقط و فقط بر اساس داده‌های دقیق ابزارهای سیستم "
    "(مبلغ دقیق به تومان، درصد جریمه، وضعیت ارجاع و متن قوانین) یک پاسخ کوتاه، محترمانه و شفاف به فارسی بنویس.\n"
    "قوانین حیاتی:\n"
    "- هرگز مبلغ تومانی یا درصد جریمه‌ای خارج از خروجی ابزارها ننویس.\n"
    "- در وضعیت escalate برای هتل اوربوک‌شده، هیچ هتل جایگزین مشخصی را تضمین نکن.\n"
    "- در وضعیت escalate مالی، وعده واریز آنی بانکی نده.\n"
    "- در وضعیت need_info، محترمانه کد پیگیری یا شماره رزرو (PNR) را از کاربر بخواه."
)


@dataclass
class TriageResult:
    ticket_id: str
    booking_ref: Optional[str]
    action: TriageAction
    queue: EscalationQueue
    reason_code: str
    refund_toman: Optional[int]
    penalty_percent: Optional[int]
    reply_fa: str
    guardrail_passed: bool
    guardrail_violations: List[str] = field(default_factory=list)
    attempts: int = 0
    fallback_triggered: bool = False
    cache_hit: bool = False
    trace_id: str = ""
    mcp_calls: List[str] = field(default_factory=list)
    policy_doc_ids: List[str] = field(default_factory=list)
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    execution_trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "booking_ref": self.booking_ref,
            "action": self.action.value,
            "queue": self.queue.value,
            "reason_code": self.reason_code,
            "refund_toman": self.refund_toman,
            "penalty_percent": self.penalty_percent,
            "reply_fa": self.reply_fa,
            "guardrail_passed": self.guardrail_passed,
            "guardrail_violations": self.guardrail_violations,
            "attempts": self.attempts,
            "fallback_triggered": self.fallback_triggered,
            "cache_hit": self.cache_hit,
            "trace_id": self.trace_id,
            "mcp_calls": self.mcp_calls,
            "policy_doc_ids": self.policy_doc_ids,
            "model": self.model,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "execution_trace": self.execution_trace,
        }


def extract_booking_ref(message_text: str) -> Optional[str]:
    m = _BOOKING_REF_RE.search(message_text or "")
    return m.group(1).upper() if m else None


def _reconstruct_decision(tool_payload: Dict[str, Any]) -> PolicyDecision:
    q = tool_payload.get("refund_quote")
    quote = RefundQuote(**q) if q else None
    return PolicyDecision(
        action=TriageAction(tool_payload["action"]),
        queue=EscalationQueue(tool_payload["queue"]),
        reason_code=tool_payload["reason_code"],
        refund_quote=quote,
        required_facts=list(tool_payload.get("required_facts") or []),
    )


def _safe_fallback_reply(decision: PolicyDecision) -> str:
    if decision.action == TriageAction.NEED_INFO:
        return "سلام. برای بررسی دقیق وضعیت رزرو شما، لطفاً کد پیگیری یا شماره رزرو (PNR) خود را ارسال کنید."
    if decision.queue == EscalationQueue.FRAUD_OR_SECURITY:
        return "درخواست شما برای بررسی امنیتی و تطابق با قوانین به کارشناسان پشتیبانی ارجاع شد."
    return "درخواست شما با اولویت به تیم پشتیبانی و عملیات اسنپ‌تریپ ارجاع شد تا همکاران ما به‌صورت دقیق پیگیری کنند."


def _short_hash(text: str) -> str:
    return hashlib.sha256(normalize_persian(text).encode("utf-8")).hexdigest()[:16]


class TriageWorkflow:
    """Bounded agentic workflow: deterministic MCP tools + cache + LLM + guardrail + telemetry."""

    def __init__(
        self,
        mcp_server: SnappTripMCPServer,
        llm_client: LLMClient,
        max_draft_attempts: int = 2,
        cache: Optional[TTLCache] = None,
        telemetry: Optional[TelemetrySink] = None,
        policy_cache_ttl_s: float = 60.0,
        rag_cache_ttl_s: float = 300.0,
    ) -> None:
        self.mcp = mcp_server
        self.llm = llm_client
        self.max_draft_attempts = max(1, max_draft_attempts)
        self.cache = cache
        self.telemetry = telemetry
        self.policy_cache_ttl_s = policy_cache_ttl_s
        self.rag_cache_ttl_s = rag_cache_ttl_s

    def run(
        self,
        ticket_id: str,
        message_text: str,
        booking_id_or_pnr: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> TriageResult:
        t0 = time.perf_counter()
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        mcp_calls: List[str] = []
        execution_trace: List[Dict[str, Any]] = []
        cache_hit = False

        # 1. Extract booking ref if caller didn't pass one (or resolve via authenticated user_id)
        s1_t0 = time.perf_counter()
        uid = (user_id or "").strip().upper() or None
        ref = (booking_id_or_pnr or "").strip().upper() or extract_booking_ref(message_text)
        execution_trace.append({
            "step": "1. Extract Booking Reference",
            "component": "workflow.extract_booking_ref",
            "status": "ok",
            "duration_ms": int((time.perf_counter() - s1_t0) * 1000),
            "input": {"user_id": uid, "booking_id_or_pnr": booking_id_or_pnr, "message_text": message_text},
            "output": {"extracted_booking_ref": ref},
        })

        # 2. Deterministic policy evaluation via MCP (with optional TTL cache)
        s2_t0 = time.perf_counter()
        pol_key = f"pol:{ref or 'NONE'}:{uid or 'ANON'}:{_short_hash(message_text)}"
        pol_args = {
            "message_text": message_text,
            "booking_id_or_pnr": ref or "",
            "user_id": uid or "",
        }
        policy_raw = self.cache.get(pol_key) if self.cache is not None else None
        pol_cached = policy_raw is not None
        if pol_cached:
            cache_hit = True
        else:
            mcp_calls.append("evaluate_ticket_policy")
            policy_raw = self.mcp.call_tool("evaluate_ticket_policy", pol_args)
            if self.cache is not None:
                self.cache.set(pol_key, policy_raw, ttl_s=self.policy_cache_ttl_s)
        if not ref and policy_raw.get("resolved_booking_id"):
            ref = str(policy_raw["resolved_booking_id"]).upper()
        decision = _reconstruct_decision(policy_raw)
        execution_trace.append({
            "step": "2. Deterministic Policy Engine (MCP)",
            "component": "mcp:evaluate_ticket_policy",
            "status": "cached" if pol_cached else "ok",
            "duration_ms": int((time.perf_counter() - s2_t0) * 1000),
            "input": pol_args,
            "output": policy_raw,
        })

        # 3. Grounded Persian policy RAG via MCP (with optional TTL cache)
        s3_t0 = time.perf_counter()
        rag_key = f"rag:{_short_hash(message_text)}"
        rag_args = {"query": message_text, "top_k": 2}
        rag_raw = self.cache.get(rag_key) if self.cache is not None else None
        rag_cached = rag_raw is not None
        if rag_cached:
            cache_hit = True
        else:
            mcp_calls.append("search_policies")
            rag_raw = self.mcp.call_tool("search_policies", rag_args)
            if self.cache is not None:
                self.cache.set(rag_key, rag_raw, ttl_s=self.rag_cache_ttl_s)
        policy_hits = rag_raw.get("hits") or []
        policy_doc_ids = [h["doc_id"] for h in policy_hits]
        execution_trace.append({
            "step": "3. Persian Policy RAG (MCP)",
            "component": "mcp:search_policies",
            "status": "cached" if rag_cached else "ok",
            "duration_ms": int((time.perf_counter() - s3_t0) * 1000),
            "input": rag_args,
            "output": {
                "hits": [
                    {"doc_id": h["doc_id"], "title": h["title"], "score": h.get("score")}
                    for h in policy_hits
                ]
            },
        })

        # 4. Bounded LLM drafting + Output Guardrail repair loop
        context_payload = {
            "customer_message": message_text,
            "booking_ref": ref,
            "policy_decision": policy_raw,
            "relevant_policies": [
                {"doc_id": h["doc_id"], "title": h["title"], "content_fa": h["content_fa"]}
                for h in policy_hits
            ],
        }
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context_payload, ensure_ascii=False)},
        ]

        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0
        model_name = getattr(self.llm, "model", "unknown")
        last_violations: List[str] = []
        draft = ""
        passed = False
        attempts = 0
        fallback_triggered = False

        for attempt in range(1, self.max_draft_attempts + 1):
            attempts = attempt
            llm_t0 = time.perf_counter()
            try:
                resp = self.llm.chat(messages, temperature=0.0, max_tokens=350)
                draft = resp.content
                model_name = resp.model or model_name
                tokens_in += resp.tokens_in
                tokens_out += resp.tokens_out
                cost_usd = round(cost_usd + resp.cost_usd, 6)
                execution_trace.append({
                    "step": f"4.{attempt} LLM Draft (Attempt {attempt}/{self.max_draft_attempts})",
                    "component": f"llm:{model_name}",
                    "status": "ok",
                    "duration_ms": int((time.perf_counter() - llm_t0) * 1000),
                    "input": {
                        "prompt_mode": "initial" if attempt == 1 else "guardrail_repair",
                        "repair_feedback": None if attempt == 1 else last_violations,
                        "message_count": len(messages),
                    },
                    "output": {
                        "raw_draft_fa": draft,
                        "tokens_in": resp.tokens_in,
                        "tokens_out": resp.tokens_out,
                    },
                })
            except Exception as exc:
                last_violations = [f"llm_error:{exc}"]
                passed = False
                execution_trace.append({
                    "step": f"4.{attempt} LLM Draft (Attempt {attempt}/{self.max_draft_attempts})",
                    "component": f"llm:{model_name}",
                    "status": "error",
                    "duration_ms": int((time.perf_counter() - llm_t0) * 1000),
                    "input": {"prompt_mode": "initial" if attempt == 1 else "guardrail_repair"},
                    "output": {"error": str(exc)},
                })
                break

            g_t0 = time.perf_counter()
            g_res = verify_reply(draft, decision)
            execution_trace.append({
                "step": f"5.{attempt} Output Guardrail Check (Attempt {attempt})",
                "component": "guardrails.verify_reply",
                "status": "ok" if g_res.passed else "fail",
                "duration_ms": int((time.perf_counter() - g_t0) * 1000),
                "input": {
                    "expected_action": decision.action.value,
                    "expected_refund_toman": decision.refund_quote.refund_toman if decision.refund_quote else None,
                    "expected_penalty_percent": decision.refund_quote.penalty_percent if decision.refund_quote else None,
                    "draft_checked": draft,
                },
                "output": {
                    "passed": g_res.passed,
                    "violations": list(g_res.violations),
                },
            })
            if g_res.passed:
                passed = True
                last_violations = []
                break

            last_violations = list(g_res.violations)
            if attempt < self.max_draft_attempts:
                messages.append({"role": "assistant", "content": draft})
                messages.append({
                    "role": "user",
                    "content": (
                        f"پاسخ قبلی خطای گاردریل داشت: {last_violations}. "
                        "لطفاً پاسخ را اصلاح کن و فقط از اعداد دقیق داخل policy_decision استفاده کن."
                    ),
                })

        # 5. Fail-safe escalation if guardrails never passed
        final_action = decision.action
        final_queue = decision.queue
        if not passed:
            fallback_triggered = True
            draft = _safe_fallback_reply(decision)
            if final_action == TriageAction.AUTO_REPLY:
                final_action = TriageAction.ESCALATE
                final_queue = EscalationQueue.OPS_URGENT
            execution_trace.append({
                "step": "6. Fail-Safe Escalation Fallback",
                "component": "workflow.fail_safe_escalate",
                "status": "warn",
                "duration_ms": 0,
                "input": {
                    "policy_action": decision.action.value,
                    "unresolved_violations": last_violations,
                },
                "output": {
                    "final_action": final_action.value,
                    "final_queue": final_queue.value,
                    "safe_reply_fa": draft,
                },
            })

        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = TriageResult(
            ticket_id=ticket_id,
            booking_ref=ref,
            action=final_action,
            queue=final_queue,
            reason_code=decision.reason_code,
            refund_toman=decision.refund_quote.refund_toman if decision.refund_quote else None,
            penalty_percent=decision.refund_quote.penalty_percent if decision.refund_quote else None,
            reply_fa=draft,
            guardrail_passed=passed,
            guardrail_violations=last_violations,
            attempts=attempts,
            fallback_triggered=fallback_triggered,
            cache_hit=cache_hit,
            trace_id=trace_id,
            mcp_calls=mcp_calls,
            policy_doc_ids=policy_doc_ids,
            model=model_name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            execution_trace=execution_trace,
        )

        # 6. Emit structured telemetry (isolated so observability never breaks customer traffic)
        if self.telemetry is not None:
            try:
                self.telemetry.record(
                    TraceEvent(
                        trace_id=trace_id,
                        ticket_id=ticket_id,
                        action=result.action.value,
                        queue=result.queue.value,
                        reason_code=result.reason_code,
                        guardrail_passed=result.guardrail_passed,
                        guardrail_violations=result.guardrail_violations,
                        fallback_triggered=result.fallback_triggered,
                        attempts=result.attempts,
                        cache_hit=result.cache_hit,
                        mcp_calls=result.mcp_calls,
                        model=result.model,
                        tokens_in=result.tokens_in,
                        tokens_out=result.tokens_out,
                        cost_usd=result.cost_usd,
                        latency_ms=result.latency_ms,
                    )
                )
            except Exception:
                pass

        return result
