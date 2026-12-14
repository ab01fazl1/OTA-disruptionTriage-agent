# SnappTrip Disruption & Refund Triage Agent

Production-minded hybrid AI system for triaging flight, train, bus, and hotel disruption/refund support tickets in Persian and Finglish.

## Business Problem

SnappTrip handles over 1M support calls (52,000+ phone hours/year) across ~220 employees. During disruption spikes (weather cancellations, airline schedule changes, peak-season hotel overbookings), support queues surge with high-stakes financial and policy questions where one wrong Toman figure or policy promise causes direct loss or customer disputes.

## Target Metrics

| Metric | Target | How it is enforced |
|---|---|---|
| Refund math exactness | 100% | Pure deterministic Python policy engine (never LLM math) |
| Triage action accuracy | >= 90% | Measured on held-out Persian + Finglish eval split |
| Policy hallucination rate | < 1% | Guardrail verifier checks every figure/ID against tool outputs |
| p95 latency | < 2.5s fast / < 6s agent | Redis disruption caching + bounded LangGraph steps |
| Cost per ticket | < $0.005 | OpenAI-compatible adapter (Ollama / vLLM / Groq / OpenRouter) |

## Five Real SnappTrip Failure Modes Modeled

1. **Flight disruption & rebooking** (airline-caused cancellation/delay -> involuntary full refund or rebook vs. voluntary passenger cancel)
2. **Opaque cancellation penalties** (system vs. charter fare brackets, hours-to-departure penalty tiers)
3. **Hotel overbooking & forced substitution** (supplier full/cancelled -> equivalent/upgrade check or full refund)
4. **Wallet vs. bank-card refund friction** (24h original-card vs. 72h different-card payout rules)
5. **Failed issuance & double-charge / airport-counter emergencies** (immediate structured escalation to ops/finance)

## Project Phases

- **Phase 1 (Current):** PostgreSQL + pgvector schema, strict domain models, and Persian/Finglish gold evaluation dataset (`dev` + `heldout`) with unit tests.
- **Phase 2:** Deterministic refund/penalty calculator + MCP tool server + pgvector policy RAG.
- **Phase 3:** FastAPI intake service + bounded LangGraph triage workflow + OpenAI-compatible LLM adapter.
- **Phase 4:** Automated eval harness comparing single-prompt baseline vs. RAG-only vs. hybrid agent across models.
- **Phase 5:** Langfuse observability, Redis disruption-event caching, async worker queue, and Locust load testing.
- **Phase 6:** Docker Compose deployment, CI eval gates, and engineering post-mortem.

## Quick Verification (Phase 1)

```bash
python3 -m data.build_eval_set
python3 -m unittest discover -s tests -v
```
