"""Observability & structured trace telemetry (Langfuse + local JSONL fallback).

Captures per-ticket latency, token usage, cost, MCP tool calls, cache hits, and
guardrail pass/fail status without ever allowing telemetry failures to break triage.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence


@dataclass(frozen=True)
class TraceEvent:
    trace_id: str
    ticket_id: str
    action: str
    queue: str
    reason_code: str
    guardrail_passed: bool
    guardrail_violations: List[str] = field(default_factory=list)
    fallback_triggered: bool = False
    attempts: int = 1
    cache_hit: bool = False
    mcp_calls: List[str] = field(default_factory=list)
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    timestamp: float = field(default_factory=time.time)


class TelemetrySink(Protocol):
    def record(self, event: TraceEvent) -> None: ...


class JsonlTelemetrySink:
    """Appends structured TraceEvents to a local JSONL file (always available, zero deps)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: TraceEvent) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class LangfuseTelemetrySink:
    """Exports traces to Langfuse when configured, falling back to local JSONL otherwise."""

    def __init__(self, fallback_path: Optional[Path] = None) -> None:
        self._fallback = JsonlTelemetrySink(fallback_path) if fallback_path else None
        self._client = None
        if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse  # optional production dependency

                self._client = Langfuse()
            except Exception:
                self._client = None

    @property
    def active_backend(self) -> str:
        return "langfuse" if self._client is not None else "jsonl_fallback"

    def record(self, event: TraceEvent) -> None:
        if self._client is not None:
            trace = self._client.trace(
                id=event.trace_id,
                name="snapptrip_ticket_triage",
                metadata={
                    "ticket_id": event.ticket_id,
                    "action": event.action,
                    "queue": event.queue,
                    "reason_code": event.reason_code,
                    "guardrail_passed": event.guardrail_passed,
                    "fallback_triggered": event.fallback_triggered,
                    "cache_hit": event.cache_hit,
                    "mcp_calls": event.mcp_calls,
                },
            )
            trace.generation(
                name="draft_and_verify",
                model=event.model,
                usage={"input": event.tokens_in, "output": event.tokens_out},
                metadata={
                    "cost_usd": event.cost_usd,
                    "latency_ms": event.latency_ms,
                    "attempts": event.attempts,
                    "violations": event.guardrail_violations,
                },
            )
        if self._fallback is not None:
            self._fallback.record(event)


def summarize_traces(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute operational KPIs from recorded JSONL traces."""
    n = len(events)
    if n == 0:
        return {
            "total_tickets": 0,
            "cache_hit_rate": 0.0,
            "guardrail_pass_rate": 0.0,
            "fallback_rate": 0.0,
            "p50_latency_ms": 0,
            "p95_latency_ms": 0,
            "total_cost_usd": 0.0,
        }
    latencies = sorted(int(e.get("latency_ms", 0)) for e in events)
    p50 = latencies[min(n - 1, max(0, math.ceil(n * 0.50) - 1))]
    p95 = latencies[min(n - 1, max(0, math.ceil(n * 0.95) - 1))]
    return {
        "total_tickets": n,
        "cache_hit_rate": round(sum(bool(e.get("cache_hit")) for e in events) / n, 4),
        "guardrail_pass_rate": round(sum(bool(e.get("guardrail_passed")) for e in events) / n, 4),
        "fallback_rate": round(sum(bool(e.get("fallback_triggered")) for e in events) / n, 4),
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "total_cost_usd": round(sum(float(e.get("cost_usd", 0.0)) for e in events), 6),
    }
