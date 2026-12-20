# OTA Disruption & Refund Triage Agent

Production-minded hybrid AI system for triaging flight, train, bus, and hotel disruption/refund support tickets in Persian and Finglish.

## Business Problem

High-volume Iranian Online Travel Agencies (OTAs) handle **1M+ support contacts/year** across hundreds of support and operations staff. During disruption spikes (Mehrabad fog closures, airline cancellations, peak-season hotel overbookings), support queues surge with high-stakes financial and policy questions where a single hallucinated Toman amount or unauthorized promise causes direct financial loss or customer disputes.

## Core Design Principle

**Never let an LLM do money math or own hard escalation boundaries.**

- **Deterministic Python (`src/policy/engine.py`)** computes exact integer-Toman refunds (`BIGINT`), enforces fare brackets (system vs. charter, voluntary vs. involuntary `>= 120` min delay waivers), and triggers mandatory escalations (`finance_reconciliation`, `ops_urgent`, `hotel_ops`, `fraud_or_security`).
- **MCP Tool Server (`src/mcp/server.py`)** exposes booking lookups, disruption checks, refund math, and Persian policy RAG behind a spec-compliant JSON-RPC 2.0 boundary.
- **Bounded Workflow + Output Guardrail (`src/agent/workflow.py`, `src/agent/guardrails.py`)** uses an OpenAI-compatible LLM (Ollama / vLLM / Groq / OpenRouter) strictly to draft concise Persian replies from verified tool outputs, verifies every Toman figure and percentage before delivery, retries once on violation, and fails safe to human escalation if violations persist.
- **Scale & Observability (`src/ops/`)** adds Redis/in-memory TTL caching to absorb 10x shared-flight disruption spikes and exports structured traces to Langfuse (with JSONL fallback).

## Held-Out Benchmark

### Live LLMs: `gemini-3.5-flash-lite` vs. Local Ollama `qwen2.5:7b` (Stratified Across All 6 Failure Modes, `n=18`)

| System | Model | Action Acc | Queue Acc | Refund Math (`n=8`) | Hallucination | Retries | Fallbacks | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_naive_prompt` | `gemini-3.5-flash-lite` | 77.8% | 61.1% | 12.5% | 22.2% | 0.0% | 0.0% | 5,173 | 30,601 |
| `1_naive_prompt` | `qwen2.5:7b` (local) | 33.3% | 33.3% | 0.0% | 27.8% | 0.0% | 0.0% | 8,349 | 12,950 |
| `2_rag_only` | `gemini-3.5-flash-lite` | 83.3% | 88.9% | 62.5% | 16.7% | 0.0% | 0.0% | 6,043 | 27,946 |
| `2_rag_only` | `qwen2.5:7b` (local) | 33.3% | 27.8% | 0.0% | 33.3% | 0.0% | 0.0% | 16,283 | 21,793 |
| `3_hybrid_mcp_guardrail` | `gemini-3.5-flash-lite` | **100.0%** | **100.0%** | **100.0%** | **0.0%** | 5.6% | 0.0% | **4,981** | **19,048** |
| `3_hybrid_mcp_guardrail` | `qwen2.5:7b` (local) | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | **0.0%** | 13,993 | 21,817 |

*Sources:* [`reports/eval_heldout_gemini_3_5_flash_lite.json`](reports/eval_heldout_gemini_3_5_flash_lite.json) and [`reports/eval_heldout_qwen25_7b.json`](reports/eval_heldout_qwen25_7b.json). Architecture beats raw model size: unassisted, local `qwen2.5:7b` scored `0.0%` on refund math, yet inside `3_hybrid_mcp_guardrail` it matched `gemini-3.5-flash-lite` at `100.0%` accuracy and `0.0%` hallucinations with zero external API dependency.

### Deterministic Offline CI Gate (`data/eval_heldout.jsonl`, `n=40`)

| System | Action Acc | Queue Acc | Refund Math (`n=20`) | Hallucination |
|---|---:|---:|---:|---:|
| `1_naive_prompt_offline` | 65.0% | 75.0% | 0.0% | 52.5% |
| `2_rag_only_offline` | 80.0% | 80.0% | 55.0% | 27.5% |
| `3_hybrid_mcp_guardrail` | **100.0%** | **100.0%** | **100.0%** | **0.0%** |

See [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) for concrete failure traces, latency findings, and what still needs real production traffic validation.

## Quickstart

### 1. Run all 47 unit tests & offline held-out eval (zero dependencies)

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
| `src/mcp/server.py` | Spec-compliant JSON-RPC 2.0 MCP tool server (6 tools) |
| `src/llm/client.py` | OpenAI-compatible client (Ollama/vLLM/Groq/OpenRouter) with retries & cost tracking |
| `src/agent/guardrails.py` | Deterministic Output Guardrail checking Persian/ASCII numbers & forbidden promises |
| `src/agent/workflow.py` | Bounded triage state machine with 1-retry guardrail repair & fail-safe escalation |
| `src/api/app.py` | FastAPI service (`GET /health`, `POST /v1/tickets/triage`, `POST /v1/mcp`) |
| `src/eval/` | 3-system benchmark harness (`Naive` vs. `RAG-Only` vs. `Hybrid MCP+Guardrail`) |
| `src/ops/` | Langfuse/JSONL telemetry sinks + Redis/in-memory TTL disruption cache |
| `loadtest/locustfile.py` | 10x disruption-spike Locust load test |
| `docs/POSTMORTEM.md` | Engineering post-mortem: trade-offs, what went wrong, and what to do differently |

## Domain Context & Inspiration

This repository is an independent engineering case study. The fare brackets, Persian/Finglish support phrasing, and disruption scenarios were modeled after public Iranian OTA support operations such as SnappTrip (see [`docs/POSTMORTEM.md`](docs/POSTMORTEM.md) for full architectural notes and benchmark details).
