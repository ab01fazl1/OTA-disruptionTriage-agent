# Engineering Post-Mortem: What Went Wrong & What I Would Do Differently

## 1. Honest Boundary Between Measured vs. Unmeasured

- **Measured and verified (38 unit tests + CI eval gate):**
  - 100% exact integer-Toman refund calculation across all 60 `dev` and 40 `heldout` cases (including voluntary charter forfeiture vs. involuntary airline cancellation overrides and the 119 vs. 120-minute flight delay boundary).
  - 100% guardrail enforcement on hallucinated Toman figures (both Persian `۴,۸۰۰,۰۰۰` and ASCII `4,800,000` digits), wrong penalty percentages, forbidden replacement-hotel promises, and prompt-injection override attempts.
  - >= 95% cache hit rate on a 50-ticket shared-flight disruption burst, cutting repeat MCP lookups to zero after the first ticket.
- **Not yet measured (must be run before production launch):**
  - **Live Persian LLM accuracy and latency:** All benchmark numbers currently come from the deterministic offline harness (`GroundedTemplateLLM`). Running `--backend openai` against local `qwen2.5:7b` (Ollama/vLLM) or Groq `llama-3.3-70b-versatile` is required to measure real guardrail-repair rates, p95 latency under GPU load, and Persian phrasing quality.
  - **Real SnappTrip tickets:** The 100-case eval set was built from documented public complaint modes (hotel overbooking, 24h/72h wallet payouts, charter penalties, double charges, airport-counter emergencies), not live production chat/call logs.

## 2. Key Architectural Decisions & Traps Caught Early

1. **Why we killed the autonomous multi-step agent loop for refund math:**
   Small open-weight models (`7B–8B`) struggle with multi-step tool orchestration and arithmetic—they hit step caps, contradict their own reasoning, or miscompute 40% of 5,000,000 Toman. Moving money math and hard escalation rules into `src/policy/engine.py` behind an MCP tool turned a brittle probabilistic loop into a 100% exact, bounded 2-attempt workflow.
2. **Persian & Finglish text normalization is non-optional:**
   Real Iranian users mix Arabic `ي/ك`, Persian `ی/ک`, half-spaces (`\u200c`), Persian digits (`۲۴`), and Finglish (`bardasht az wallet`, `bilit charter`). Without `normalize_persian()` in both the RAG retriever and the Output Guardrail, Persian-digit numbers like `۳,۵۰۰,۰۰۰` would slip right past an ASCII-only guardrail regex.
3. **Observability must never take down customer traffic:**
   Wrapping `telemetry.record()` in strict isolation guarantees that a Langfuse outage or disk error never blocks a passenger's triage reply.

## 3. What I Would Do Differently for Real Production at SnappTrip

1. **Start with a real PostgreSQL + `pgvector` repository adapter and `bge-m3` embeddings:**
   Right now `BookingRepository` is in-memory and `PolicyStore` defaults to lexical+bigram retrieval (with an `embed_fn` hook). In production, wire `psycopg` directly to `schema.sql` and run hybrid BM25 + `pgvector` (`bge-m3`) search over live airline/hotel policy versions.
2. **Decouple burst intake with an async worker queue (Redis Streams / Kafka):**
   A synchronous FastAPI endpoint with a 3–5s LLM call will exhaust worker threads during a 10x airport closure. Putting `POST /v1/tickets/triage` behind an async queue + webhook/WebSocket reply keeps API intake sub-50ms even during massive spikes.
3. **Add Persian ASR / phone-transcript intake:**
   SnappTrip's 52,000+ annual phone hours mean a huge share of disruption tickets arrive by voice. Adding a Persian Whisper/ASR preprocessing stage before `TriageWorkflow.run()` (which already models `channel="phone_transcript"`) unlocks the biggest operational ROI.
4. **Turn `eval_dev.jsonl` into a live human-in-the-loop flywheel:**
   Every ticket where the Output Guardrail triggers `fallback_triggered=True` or a human ops agent edits the draft should automatically feed back into the eval suite as a new regression test.
