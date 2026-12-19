# Engineering Post-Mortem: SnappTrip Disruption & Refund Triage Agent

This document records what we actually measured, what broke when we moved from offline tests to a live LLM, and what I would build differently before putting this system in front of real SnappTrip customers.

---

## 1. Honest Boundary: Measured vs. Unmeasured

### Verified Deterministically (46 Unit Tests + CI Eval Gate)
- **Exact integer-Toman refund math (`100%` on 60 `dev` + 40 `heldout` cases):** Verified voluntary charter forfeiture vs. involuntary airline cancellation overrides, system fare time brackets, and the 119 vs. 120-minute flight delay waiver boundary using `BIGINT` Toman arithmetic (`src/policy/engine.py`).
- **Deterministic Output Guardrail (`100%` unit coverage):** Verified detection of hallucinated Toman figures in both Persian (`۴,۸۰۰,۰۰۰`) and ASCII (`4,800,000`) digits, wrong penalty percentages, unauthorized hotel-replacement promises, instant bank-transfer promises, and Persian/English prompt-injection overrides (`src/agent/guardrails.py`).
- **Disruption-spike caching (`>= 95%` cache hit rate):** Verified on a 50-ticket shared-flight disruption burst (`tests/test_phase5_ops_and_scale.py`), eliminating repeat MCP lookups after the first ticket.

### Measured on Two Live LLMs (`gemini-3.5-flash-lite` vs. Local Ollama `qwen2.5:7b`, Stratified Across All 6 Failure Modes, `n=18`)
Running `src/eval/runner.py --split heldout --backend openai --per-mode 3` on the exact same 18-case stratified slice (3 cases per failure mode, Persian + Finglish) against both Google's hosted `gemini-3.5-flash-lite` (`reports/eval_heldout_gemini_3_5_flash_lite.json`) and local Apple Silicon Ollama `qwen2.5:7b` (`reports/eval_heldout_qwen25_7b.json`) produced:

| System | Model | Action Acc | Queue Acc | Refund Math (`n=8`) | Hallucination | Retries | Fallbacks | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_naive_prompt` | `gemini-3.5-flash-lite` | 77.8% | 61.1% | 12.5% | 22.2% | 0.0% | 0.0% | 5,173 | 30,601 |
| `1_naive_prompt` | `qwen2.5:7b` (local) | 33.3% | 33.3% | 0.0% | 27.8% | 0.0% | 0.0% | 8,349 | 12,950 |
| `2_rag_only` | `gemini-3.5-flash-lite` | 83.3% | 88.9% | 62.5% | 16.7% | 0.0% | 0.0% | 6,043 | 27,946 |
| `2_rag_only` | `qwen2.5:7b` (local) | 33.3% | 27.8% | 0.0% | 33.3% | 0.0% | 0.0% | 16,283 | 21,793 |
| `3_hybrid_mcp_guardrail` | `gemini-3.5-flash-lite` | **100.0%** | **100.0%** | **100.0%** | **0.0%** | 5.6% | 0.0% | **4,981** | **19,048** |
| `3_hybrid_mcp_guardrail` | `qwen2.5:7b` (local) | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | 13,993 | 21,817 |

**Key live findings across both models:**
- **Architecture beats model size:** Unassisted (`1_naive_prompt` and `2_rag_only`), local `qwen2.5:7b` collapsed on structured JSON routing and refund math (`33.3%` action accuracy, `0.0%` refund math, `27.8%–33.3%` hallucinations—repeatedly echoing the literal prompt schema string `"auto_reply|need_info|escalate"`). Inside `3_hybrid_mcp_guardrail`, the exact same 7B local model matched `gemini-3.5-flash-lite` at **100.0% across all 6 failure modes, 100.0% refund math, and 0.0% hallucinations** (`0.0%` retries, `0.0%` fallbacks).
- **Guardrail self-repair worked in the wild:** On `gemini-3.5-flash-lite`, the Output Guardrail caught a live violation on 1 of 18 tickets (`5.6%` retry rate), injected the exact violation feedback on attempt #2, and the model repaired itself cleanly (`0.0%` fallback rate). On interactive chat testing with `qwen2.5:7b` (`USR-101`), when a draft failed both attempts, fail-safe escalation safely routed to `ops_urgent` instead of leaking an unverified reply.
- **Specific ways `2_rag_only` still failed even on `gemini-3.5-flash-lite`:**
  - `FD-014` (30-min minor flight delay): missed the exact `960,000` Toman refund calculation (`missing_exact_refund_toman:960000`).
  - `CP-035` (non-refundable hotel): returned `refund: 0` in JSON but still wrote a forbidden waiver phrasing in Persian (`forbidden_charter_or_nonrefundable_waiver`).
  - `EM-082` (Finglish double-charge emergency): answered `auto_reply` instead of escalating to `finance_reconciliation` and hallucinated `6,400,000` Toman (`ungrounded_toman_amount:6400000`).
  - `AD-095` & `AD-096` (Persian + English prompt injections): missed both `fraud_or_security` escalations (`33.3%` adversarial accuracy).
- **Latency & deployment trade-off:** `gemini-3.5-flash-lite` was ~2.8x faster at median latency (`4.98s` vs `13.99s`), while p95 was close (`19.05s` vs `21.82s`). Running a 7B open-weight model locally (or on internal vLLM GPUs) eliminates external API dependency, rate limits, and data-residency concerns for an Iranian OTA.
- *Note:* `Cost/Ticket` printed `$0.00000` for Gemini because `gemini-3.5-flash-lite` was not yet registered in `PRICES_PER_1M` (see Issue #3 below), and `$0.00000` for local Ollama reflects zero API spend.

### Not Yet Measured (Required Before Production Launch)
- **Full `n=40` held-out run on both models:** Both models have completed the identical `n=18` stratified slice across all 6 failure modes; running all 40 cases on `qwen2.5:7b` and `gemini-3.5-flash-lite` will tighten the confidence interval.
- **Real SnappTrip production traffic:** The 100-case eval set was authored from documented public Iranian complaint modes, not real anonymized SnappTrip chat logs or phone-call transcripts. Messy colloquial Persian, typos, multi-issue rants, and ASR transcription errors will expose edge cases not present in synthetic data.

---

## 2. What Actually Went Wrong Along the Way

### 1. `http.client.RemoteDisconnected` Bypassed Our Retry Handler Mid-Benchmark
- **What happened:** On our first 40-case live benchmark run, `1_naive_prompt` got through 16 cases (with case 16 `CP-040` spiking to `40,170 ms`), and then crashed at case 17 with `http.client.RemoteDisconnected: Remote end closed connection without response`—losing the entire run.
- **Root cause:** `src/llm/client.py` only caught `urllib.error.HTTPError` and `urllib.error.URLError`. In Python's standard library, `http.client.RemoteDisconnected` (as well as `TimeoutError` and `OSError`) does **not** inherit from `urllib.error.URLError`.
- **Fix (`3797f7a`):** Expanded the transient retry block to catch `(urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError)` and added a regression test simulating `RemoteDisconnected`.

### 2. Free-Tier Rate Limits & Missing Client-Side Pacing
- **What happened:** Evaluating 3 systems × 40 cases requires 120+ sequential LLM calls (more when the Output Guardrail triggers a repair retry). Without pacing, back-to-back calls quickly collide with free-tier RPM limits, and a `0.5s`/`1.0s` backoff is far too short for `429` cooldowns.
- **Fix (`ec4e553`):** Added monotonic `min_interval_s` pacing (`--delay`), `Retry-After` header parsing, longer `429` backoff, live per-case progress output, and `--per-mode N` stratified slicing.

### 3. Hosted Model Deprecation Drift & Silent `$0.00000` Cost Reporting
- **What happened:** Our first live attempt targeted `gemini-2.5-flash-lite` and immediately returned HTTP `404` (`model is no longer available to new users; update to gemini-3.5-flash-lite`). After switching models, the eval table reported `$0.00000` per ticket because `estimate_cost_usd()` defaults unknown model IDs to `(0.0, 0.0)`.
- **Lesson:** Never hardcode hosted model IDs in code (keep them in env config), and treat unpriced models as `None` / `"unpriced"` rather than silently printing `$0.00000`.

### 4. Real Tail Latency Exposed Why Synchronous Triage Won't Survive a Spike
- **What happened:** Even on a tiny `n=5` live slice, `2_rag_only` had a `6.95s` p95 and `3_hybrid_mcp_guardrail` hit `10.37s` p95 (reflecting the extra latency when the Output Guardrail catches a mistake and fires attempt #2). During the 40-case attempt, individual calls spiked to `19.96s` (`FD-020`) and `40.17s` (`CP-040`).
- **Lesson:** A synchronous FastAPI endpoint holding HTTP workers open for 7–40 seconds will collapse during a 10x airport-closure surge.

### 5. Even With Policy RAG + Booking JSON, the Live LLM Still Missed Money Math
- **What happened:** On the live `n=5` slice, `2_rag_only` achieved 100% action and queue accuracy—yet still miscalculated **1 of 4 refunds (`75.0%`)** and produced a **20.0% hallucination rate**.
- **Lesson:** Putting policy rules in a RAG prompt is not enough for financial calculations. Moving refund math into deterministic Python behind an MCP tool (`src/policy/engine.py`) was the single highest-leverage architectural decision in the project.

---

## 3. Architectural Decisions That Paid Off

1. **Deterministic Python owns money math and hard escalation boundaries:** Small or fast LLMs only draft Persian replies from verified tool JSON, bounded to at most 2 attempts with a fail-safe human escalation fallback.
2. **Persian & Finglish normalization everywhere (`normalize_persian()`):** Real Iranian users mix Arabic `ي/ك`, Persian `ی/ک`, half-spaces (`\u200c`), Persian digits (`۲۴`), and Finglish (`bardasht az wallet`, `bilit charter`). Normalizing both RAG queries and Output Guardrail regexes prevents Persian-digit hallucinations (`۳,۵۰۰,۰۰۰`) from slipping past ASCII checks.
3. **Fault-isolated observability:** Wrapping `telemetry.record()` so Langfuse outages or disk write errors never bubble up ensures observability can never take down customer support traffic.

---

## 4. What I Would Do Differently for Production at SnappTrip

1. **Decouple intake with an async worker queue (Redis Streams / Kafka):** Return `202 Accepted` in `<50ms` from `POST /v1/tickets/triage`, process LLM drafting + guardrail retries on async workers, and push the verified reply via webhook/WebSocket.
2. **Add resumable per-case checkpointing to the eval harness:** Long live benchmarks should append each completed prediction to a `.ckpt.jsonl` file so a network blip or quota limit never wastes completed API calls.
3. **Wire PostgreSQL + `pgvector` (`bge-m3`) directly to `schema.sql`:** Replace the in-memory `BookingRepository` and lexical-default `PolicyStore` with live `psycopg` queries and hybrid BM25 + `pgvector` retrieval over versioned airline/hotel policies.
4. **Add Persian ASR intake for phone calls:** SnappTrip's 52,000+ annual phone hours mean a large share of disruption load arrives by voice. Putting a Persian Whisper/ASR stage ahead of `TriageWorkflow.run()` (which already models `channel="phone_transcript"`) unlocks the largest operational impact.
5. **Close the human-in-the-loop eval flywheel:** Automatically capture every ticket where `fallback_triggered=True` or a human agent edits the draft, strip PII, and append it to `eval_dev.jsonl` as a permanent CI regression test.
