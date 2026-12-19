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
    "- اگر reason_code برابر greeting_awaiting_issue باشد، کاربر هنوز مشکلی مطرح نکرده است؛ فقط محترمانه احوالپرسی کن و بپرس چه کمکی می‌توانی بکنی (هیچ اشاره‌ای به وضعیت رزرو، کنسلی یا مبلغ نکن).\n"
    "- در سایر وضعیت‌های need_info، محترمانه کد پیگیری یا شماره رزرو (PNR) را از کاربر بخواه."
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
    if decision.reason_code == "greeting_awaiting_issue":
        return "سلام! خوش آمدید. چطور می‌توانم در مورد رزرو پرواز، هتل، قطار یا اتوبوس به شما کمک کنم؟"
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

        def _add_trace(
            step: str,
            function: str,
            category: str,
            description: str,
            status: str,
            step_t0: float,
            inp: Any,
            output: Any,
        ) -> None:
            now = time.perf_counter()
            execution_trace.append({
                "step": step,
                "component": function,
                "function": function,
                "category": category,
                "description": description,
                "status": status,
                "offset_ms": int((step_t0 - t0) * 1000),
                "duration_ms": int((now - step_t0) * 1000),
                "input": inp,
                "output": output,
            })

        # 1. Extract booking ref if caller didn't pass one (or resolve via authenticated user_id)
        s1_t0 = time.perf_counter()
        uid = (user_id or "").strip().upper() or None
        explicit_ref = (booking_id_or_pnr or "").strip().upper() or None
        regex_ref = extract_booking_ref(message_text)
        ref = explicit_ref or regex_ref
        _add_trace(
            step="Extract Booking Reference",
            function="src.agent.workflow.extract_booking_ref()",
            category="workflow",
            description=(
                "Checked explicit booking_id_or_pnr and ran regex scan on message_text; "
                + (f"found {ref}." if ref else "none in text — will look up via user_id.")
            ),
            status="ok",
            step_t0=s1_t0,
            inp={"user_id": uid, "booking_id_or_pnr": explicit_ref, "message_text": message_text},
            output={"regex_match": regex_ref, "resolved_ref_so_far": ref},
        )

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
        if self.cache is not None:
            _add_trace(
                step="Policy Cache Lookup",
                function="src.ops.cache.TTLCache.get()",
                category="cache",
                description="Checked TTL cache to avoid duplicate DB/policy work during disruption spikes.",
                status="hit" if pol_cached else "miss",
                step_t0=s2_t0,
                inp={"cache_key": pol_key, "ttl_s": self.policy_cache_ttl_s},
                output={"cache_hit": pol_cached},
            )
        if pol_cached:
            cache_hit = True
        else:
            db_t0 = time.perf_counter()
            matched_booking = self.mcp.repo.find(ref) if ref else None
            lookup_method = "BookingRepository.find(ref)" if matched_booking else "none"
            if matched_booking is None and uid:
                matched_booking = self.mcp.repo.find_latest_by_user_id(uid)
                lookup_method = "BookingRepository.find_latest_by_user_id(user_id)"
            _add_trace(
                step="Database / Booking Lookup",
                function=f"src.mcp.server.{lookup_method}",
                category="db",
                description=(
                    f"Resolved active {matched_booking.service_type.value} booking {matched_booking.booking_id} from repository."
                    if matched_booking
                    else "No matching booking found for ref or user_id."
                ),
                status="ok" if matched_booking else "warn",
                step_t0=db_t0,
                inp={"booking_id_or_pnr": ref, "user_id": uid},
                output={
                    "booking_id": matched_booking.booking_id,
                    "pnr": matched_booking.pnr,
                    "service_type": matched_booking.service_type.value,
                    "fare_type": matched_booking.fare_type.value,
                    "supplier_name": matched_booking.supplier_name,
                    "total_paid_toman": matched_booking.total_paid_toman,
                    "hours_until_departure": matched_booking.hours_until_departure,
                    "status": matched_booking.status,
                    "delay_minutes": matched_booking.delay_minutes,
                    "involuntary_disruption": matched_booking.involuntary_disruption,
                    "duplicate_charge_detected": matched_booking.duplicate_charge_detected,
                    "wallet_refund_settled": matched_booking.wallet_refund_settled,
                } if matched_booking else {"booking": None},
            )

            mcp_t0 = time.perf_counter()
            mcp_calls.append("evaluate_ticket_policy")
            policy_raw = self.mcp.call_tool("evaluate_ticket_policy", pol_args)
            if self.cache is not None:
                self.cache.set(pol_key, policy_raw, ttl_s=self.policy_cache_ttl_s)
            _add_trace(
                step="Deterministic Policy Engine (MCP)",
                function="mcp:evaluate_ticket_policy -> src.policy.engine.evaluate_policy()",
                category="policy",
                description=(
                    f"Evaluated deterministic fare/escalation rules (no LLM): "
                    f"action={policy_raw.get('action')}, queue={policy_raw.get('queue')}, reason={policy_raw.get('reason_code')}."
                ),
                status="ok",
                step_t0=mcp_t0,
                inp=pol_args,
                output=policy_raw,
            )
        if not ref and policy_raw.get("resolved_booking_id"):
            ref = str(policy_raw["resolved_booking_id"]).upper()
        decision = _reconstruct_decision(policy_raw)

        # 3. Grounded Persian policy RAG via MCP (skip when user only sent a greeting)
        s3_t0 = time.perf_counter()
        if decision.reason_code == "greeting_awaiting_issue":
            rag_raw = {"hits": []}
            _add_trace(
                step="Policy RAG Skipped (Greeting Only)",
                function="src.agent.workflow.skip_rag_for_greeting()",
                category="rag",
                description="Customer only greeted without stating an issue; skipped policy retrieval so the LLM doesn't volunteer unrelated booking details.",
                status="ok",
                step_t0=s3_t0,
                inp={"reason_code": decision.reason_code},
                output={"hits": []},
            )
        else:
            rag_key = f"rag:{_short_hash(message_text)}"
            rag_args = {"query": message_text, "top_k": 2}
            rag_raw = self.cache.get(rag_key) if self.cache is not None else None
            rag_cached = rag_raw is not None
            if self.cache is not None:
                _add_trace(
                    step="Policy RAG Cache Lookup",
                    function="src.ops.cache.TTLCache.get()",
                    category="cache",
                    description="Checked TTL cache for previously retrieved Persian policy documents.",
                    status="hit" if rag_cached else "miss",
                    step_t0=s3_t0,
                    inp={"cache_key": rag_key, "ttl_s": self.rag_cache_ttl_s},
                    output={"cache_hit": rag_cached},
                )
            if rag_cached:
                cache_hit = True
            else:
                rag_t0 = time.perf_counter()
                from src.rag.policy_store import tokenize as _rag_tokenize

                norm_q = normalize_persian(message_text)
                expanded_tokens = _rag_tokenize(message_text)
                mcp_calls.append("search_policies")
                rag_raw = self.mcp.call_tool("search_policies", rag_args)
                if self.cache is not None:
                    self.cache.set(rag_key, rag_raw, ttl_s=self.rag_cache_ttl_s)
                _add_trace(
                    step="Persian/Finglish Policy RAG (MCP)",
                    function="mcp:search_policies -> src.rag.policy_store.PolicyStore.search()",
                    category="rag",
                    description="Normalized Persian/Arabic variants & Finglish synonyms, then scored and retrieved top-2 policy docs.",
                    status="ok",
                    step_t0=rag_t0,
                    inp={
                        "raw_query": message_text,
                        "normalized_query": norm_q,
                        "expanded_tokens_sample": expanded_tokens[:16],
                        "top_k": 2,
                    },
                    output=rag_raw,
                )
        policy_hits = rag_raw.get("hits") or []
        policy_doc_ids = [h["doc_id"] for h in policy_hits]

        # 4. Assemble exact LLM prompt payload
        p_t0 = time.perf_counter()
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
        _add_trace(
            step="Build Grounded LLM Prompt",
            function="src.agent.workflow.build_messages()",
            category="workflow",
            description="Packaged system instructions, verified PolicyDecision JSON, and top-2 Persian policies into chat messages.",
            status="ok",
            step_t0=p_t0,
            inp={"policy_doc_ids": policy_doc_ids, "booking_ref": ref},
            output={"messages": messages},
        )

        tokens_in = 0
        tokens_out = 0
        cost_usd = 0.0
        model_name = getattr(self.llm, "model", "unknown")
        last_violations: List[str] = []
        draft = ""
        passed = False
        attempts = 0
        fallback_triggered = False

        from src.agent.guardrails import extract_integers, extract_percentages

        for attempt in range(1, self.max_draft_attempts + 1):
            attempts = attempt
            llm_t0 = time.perf_counter()
            llm_endpoint = getattr(self.llm, "base_url", "in-process-stub")
            sent_messages = [dict(m) for m in messages]
            try:
                resp = self.llm.chat(messages, temperature=0.0, max_tokens=350)
                draft = resp.content
                model_name = resp.model or model_name
                tokens_in += resp.tokens_in
                tokens_out += resp.tokens_out
                cost_usd = round(cost_usd + resp.cost_usd, 6)
                _add_trace(
                    step=f"LLM Call (Attempt {attempt}/{self.max_draft_attempts})",
                    function=f"src.llm.client.{type(self.llm).__name__}.chat()",
                    category="llm",
                    description=(
                        f"Sent {len(sent_messages)} chat messages to {model_name} "
                        f"({'initial draft' if attempt == 1 else 'guardrail self-repair retry'})."
                    ),
                    status="ok",
                    step_t0=llm_t0,
                    inp={
                        "endpoint": llm_endpoint,
                        "model": model_name,
                        "temperature": 0.0,
                        "max_tokens": 350,
                        "messages_sent": sent_messages,
                    },
                    output={
                        "raw_draft_fa": draft,
                        "tokens_in": resp.tokens_in,
                        "tokens_out": resp.tokens_out,
                        "cost_usd": resp.cost_usd,
                    },
                )
            except Exception as exc:
                last_violations = [f"llm_error:{exc}"]
                passed = False
                _add_trace(
                    step=f"LLM Call Failed (Attempt {attempt}/{self.max_draft_attempts})",
                    function=f"src.llm.client.{type(self.llm).__name__}.chat()",
                    category="llm",
                    description=f"LLM call raised an exception: {exc}",
                    status="error",
                    step_t0=llm_t0,
                    inp={"endpoint": llm_endpoint, "model": model_name, "messages_sent": sent_messages},
                    output={"error": str(exc)},
                )
                break

            g_t0 = time.perf_counter()
            g_res = verify_reply(draft, decision)
            extracted_ints = sorted(extract_integers(draft))
            extracted_pcts = sorted(extract_percentages(draft))
            allowed_amounts = (
                sorted({
                    decision.refund_quote.total_paid_toman,
                    decision.refund_quote.refund_toman,
                    decision.refund_quote.penalty_toman,
                })
                if decision.refund_quote
                else []
            )
            _add_trace(
                step=f"Output Guardrail Verification (Attempt {attempt})",
                function="src.agent.guardrails.verify_reply()",
                category="guardrail",
                description=(
                    "Draft passed all Toman math, percentage, and forbidden-promise checks."
                    if g_res.passed
                    else f"Blocked unsafe/ungrounded draft — {len(g_res.violations)} violation(s): {', '.join(g_res.violations)}."
                ),
                status="ok" if g_res.passed else "fail",
                step_t0=g_t0,
                inp={
                    "draft_checked": draft,
                    "expected_action": decision.action.value,
                    "expected_queue": decision.queue.value,
                    "expected_refund_toman": decision.refund_quote.refund_toman if decision.refund_quote else None,
                    "expected_penalty_percent": decision.refund_quote.penalty_percent if decision.refund_quote else None,
                    "allowed_toman_amounts": allowed_amounts,
                },
                output={
                    "passed": g_res.passed,
                    "extracted_integers": extracted_ints,
                    "extracted_percentages": extracted_pcts,
                    "violations": list(g_res.violations),
                },
            )
            if g_res.passed:
                passed = True
                last_violations = []
                break

            last_violations = list(g_res.violations)
            if attempt < self.max_draft_attempts:
                rep_t0 = time.perf_counter()
                repair_msg = (
                    f"پاسخ قبلی خطای گاردریل داشت: {last_violations}. "
                    "لطفاً پاسخ را اصلاح کن و فقط از اعداد دقیق داخل policy_decision استفاده کن."
                )
                messages.append({"role": "assistant", "content": draft})
                messages.append({"role": "user", "content": repair_msg})
                _add_trace(
                    step="Inject Guardrail Self-Repair Prompt",
                    function="src.agent.workflow.append_repair_feedback()",
                    category="workflow",
                    description="Appended failed draft + exact guardrail violation codes to conversation for Attempt 2.",
                    status="warn",
                    step_t0=rep_t0,
                    inp={"violations": last_violations},
                    output={"repair_prompt_fa": repair_msg},
                )

        # 5. Fail-safe escalation if guardrails never passed
        final_action = decision.action
        final_queue = decision.queue
        if not passed:
            fs_t0 = time.perf_counter()
            fallback_triggered = True
            draft = _safe_fallback_reply(decision)
            if final_action == TriageAction.AUTO_REPLY:
                final_action = TriageAction.ESCALATE
                final_queue = EscalationQueue.OPS_URGENT
            _add_trace(
                step="Fail-Safe Escalation Fallback",
                function="src.agent.workflow._safe_fallback_reply()",
                category="fallback",
                description=(
                    f"LLM failed guardrail after {attempts} attempt(s); suppressed raw draft and "
                    f"overrode action to {final_action.value} (queue={final_queue.value})."
                ),
                status="warn",
                step_t0=fs_t0,
                inp={"policy_action": decision.action.value, "unresolved_violations": last_violations},
                output={"final_action": final_action.value, "final_queue": final_queue.value, "safe_reply_fa": draft},
            )

        # 6. Emit structured telemetry (isolated so observability never breaks customer traffic)
        if self.telemetry is not None:
            tel_t0 = time.perf_counter()
            tel_ok = True
            tel_err = None
            try:
                self.telemetry.record(
                    TraceEvent(
                        trace_id=trace_id,
                        ticket_id=ticket_id,
                        action=final_action.value,
                        queue=final_queue.value,
                        reason_code=decision.reason_code,
                        guardrail_passed=passed,
                        guardrail_violations=last_violations,
                        fallback_triggered=fallback_triggered,
                        attempts=attempts,
                        cache_hit=cache_hit,
                        mcp_calls=mcp_calls,
                        model=model_name,
                        tokens_in=tokens_in,
                        tokens_out=tokens_out,
                        cost_usd=cost_usd,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
            except Exception as exc:
                tel_ok = False
                tel_err = str(exc)
            _add_trace(
                step="Record Telemetry Trace",
                function=f"src.ops.telemetry.{type(self.telemetry).__name__}.record()",
                category="telemetry",
                description="Emitted structured TraceEvent (isolated so telemetry errors never break customer replies).",
                status="ok" if tel_ok else "warn",
                step_t0=tel_t0,
                inp={"trace_id": trace_id, "backend": getattr(self.telemetry, "active_backend", type(self.telemetry).__name__)},
                output={"recorded": tel_ok, "error": tel_err},
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        return TriageResult(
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
