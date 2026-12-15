# SnappTrip Disruption & Refund Triage Agent

Production-minded hybrid AI system for triaging flight, train, bus, and hotel disruption/refund support tickets in Persian and Finglish.

## Business Problem

SnappTrip handles over **1M support calls (52,000+ phone hours/year)** across ~220 employees. During disruption spikes (Mehrabad fog closures, airline cancellations, peak-season hotel overbookings), support queues surge with high-stakes financial and policy questions where a single hallucinated Toman amount or unauthorized promise causes direct financial loss or customer disputes.

## Core Design Principle

**Never let an LLM do money math or own hard escalation boundaries.**

- **Deterministic Python (`src/policy/engine.py`)** computes exact integer-Toman refunds (`BIGINT`), enforces fare brackets (system vs. charter, voluntary vs. involuntary `>= 120` min delay waivers), and triggers mandatory escalations (`finance_reconciliation`, `ops_urgent`, `hotel_ops`, `fraud_or_security`).
- **MCP Tool Server (`src/mcp/server.py`)** exposes booking lookups, disruption checks, refund math, and Persian policy RAG behind a spec-compliant JSON-RPC 2.0 boundary.
- **Bounded Workflow + Output Guardrail (`src/agent/workflow.py`, `src/agent/guardrails.py`)** uses an OpenAI-compatible LLM (Ollama / vLLM / Groq / OpenRouter) strictly to draft concise Persian replies from verified tool outputs, verifies every Toman figure and percentage before delivery, retries once on violation, and fails safe to human escalation if violations persist.
- **Scale & Observability (`src/ops/`)** adds Redis/in-memory TTL caching to absorb 10x shared-flight disruption spikes and exports structured traces to Langfuse (with JSONL fallback).

## Held-Out Benchmark (`data/eval_heldout.jsonl`, `n=40`)

| System | Action Acc | Queue Acc | Refund Math | Hallucination | p95 (ms) | Cost/Ticket |
|---|---:|---:|---:|---:|---:|---:|
| `1_naive_prompt_offline` | 65.0% | 75.0% | 0.0% | 52.5% | 0 | $0.00000 |
| `2_rag_only_offline` | 80.0% | 80.0% | 55.0% | 27.5% | 0 | $0.00000 |
| `3_hybrid_mcp_guardrail` | **100.0%** | **100.0%** | **100.0%** | **0.0%** | 0 | $0.00000 |

*Note:* The table above reflects the deterministic offline verification harness (`reports/eval_heldout_offline.json`). See [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) for what is measured vs. what still requires live open-weight LLM evaluation on real traffic.

## Quickstart

### 1. Run all 38 unit tests & offline held-out eval (zero dependencies)

```bash
./scripts/check.sh
python3 -m src.eval.runner --split heldout --backend offline
```

### 2. Run live evals against Ollama, vLLM, Groq, or OpenRouter

```bash
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b LLM_API_KEY=ollama \
  python3 -m src.eval.runner --split heldout --backend openai --out reports/eval_heldout_qwen.json
```

### 3. Run the full stack with Docker Compose (FastAPI + Postgres/pgvector + Redis)

```bash
cp .env.example .env
docker compose up --build
```

### 4. Simulate a 10x airport-closure spike with Locust

```bash
locust -f loadtest/locustfile.py --headless -u 50 -r 10 --run-time 60s --host "$API_BASE_URL"
```

## Repository Layout

| Path | Role |
|---|---|
| `schema.sql` | PostgreSQL 16 + `pgvector` schema (all monetary columns as `BIGINT` Toman) |
| `src/domain/models.py` | Strict domain enums & dataclasses (`BookingSnapshot`, `GoldEvalCase`) |
| `src/policy/engine.py` | Deterministic integer-Toman refund calculator & hard escalation router |
| `src/rag/policy_store.py` | Persian-normalized policy docs + Finglish bridge + hybrid lexical/vector RAG |
| `src/mcp/server.py` | Spec-compliant JSON-RPC 2.0 MCP tool server (5 tools) |
| `src/llm/client.py` | OpenAI-compatible client (Ollama/vLLM/Groq/OpenRouter) with retries & cost tracking |
| `src/agent/guardrails.py` | Deterministic Output Guardrail checking Persian/ASCII numbers & forbidden promises |
| `src/agent/workflow.py` | Bounded triage state machine with 1-retry guardrail repair & fail-safe escalation |
| `src/api/app.py` | FastAPI service (`GET /health`, `POST /v1/tickets/triage`, `POST /v1/mcp`) |
| `src/eval/` | 3-system benchmark harness (`Naive` vs. `RAG-Only` vs. `Hybrid MCP+Guardrail`) |
| `src/ops/` | Langfuse/JSONL telemetry sinks + Redis/in-memory TTL disruption cache |
| `loadtest/locustfile.py` | 10x disruption-spike Locust load test |
| `docs/POSTMORTEM.md` | Engineering post-mortem: trade-offs, what went wrong, and what to do differently |
