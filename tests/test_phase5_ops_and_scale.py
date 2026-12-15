"""Unit tests for Phase 5: TTL caching, 50-ticket disruption spike, and resilient telemetry."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.agent.workflow import TriageWorkflow
from src.domain.models import BookingSnapshot, FareType, ServiceType, TriageAction
from src.eval.baselines import GroundedTemplateLLM
from src.mcp.server import BookingRepository, SnappTripMCPServer
from src.ops.cache import InMemoryTTLCache
from src.ops.telemetry import JsonlTelemetrySink, LangfuseTelemetrySink, summarize_traces


class _CrashingSink:
    def record(self, event) -> None:
        raise RuntimeError("telemetry backend down")


class Phase5OpsAndScaleTests(unittest.TestCase):
    def test_in_memory_ttl_cache_hits_misses_and_expiry(self) -> None:
        now = {"t": 100.0}
        cache = InMemoryTTLCache(clock_fn=lambda: now["t"])
        self.assertIsNone(cache.get("k1"))
        cache.set("k1", {"ok": True}, ttl_s=30.0)
        self.assertEqual(cache.get("k1"), {"ok": True})
        now["t"] = 131.0  # Past TTL
        self.assertIsNone(cache.get("k1"))

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 2)

    def test_50_ticket_disruption_spike_absorbs_load_with_cache_and_telemetry(self) -> None:
        booking = BookingSnapshot(
            booking_id="ST-FL-9000", pnr="STF100", service_type=ServiceType.FLIGHT,
            fare_type=FareType.CHARTER, supplier_name="ماهان",
            total_paid_toman=4_800_000, hours_until_departure=6.0,
            status="cancelled_by_supplier", involuntary_disruption=True,
        )
        mcp = SnappTripMCPServer(BookingRepository([booking]))
        cache = InMemoryTTLCache()

        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "traces.jsonl"
            sink = JsonlTelemetrySink(trace_path)
            wf = TriageWorkflow(mcp, GroundedTemplateLLM(), cache=cache, telemetry=sink)

            for i in range(50):
                res = wf.run(f"SPIKE-{i}", "سلام پرواز STF100 با ماهان کنسل شده کل مبلغ برمیگرده؟")
                self.assertEqual(res.action, TriageAction.AUTO_REPLY)
                self.assertTrue(res.guardrail_passed)
                if i == 0:
                    self.assertFalse(res.cache_hit)
                    self.assertEqual(len(res.mcp_calls), 2)
                else:
                    self.assertTrue(res.cache_hit)
                    self.assertEqual(len(res.mcp_calls), 0)

            events = sink.read_all()
            self.assertEqual(len(events), 50)
            summary = summarize_traces(events)
            self.assertEqual(summary["total_tickets"], 50)
            self.assertGreaterEqual(summary["cache_hit_rate"], 0.95)
            self.assertEqual(summary["guardrail_pass_rate"], 1.0)
            self.assertGreaterEqual(cache.stats()["hit_rate"], 0.95)

    def test_crashing_telemetry_sink_never_breaks_triage(self) -> None:
        mcp = SnappTripMCPServer(BookingRepository([]))
        wf = TriageWorkflow(mcp, GroundedTemplateLLM(), telemetry=_CrashingSink())
        res = wf.run("T-ERR", "سلام پروازم کنسل شده کی پولمو میدین؟")
        self.assertEqual(res.action, TriageAction.NEED_INFO)
        self.assertTrue(res.guardrail_passed)

    def test_langfuse_sink_falls_back_cleanly_without_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sink = LangfuseTelemetrySink(fallback_path=Path(tmp) / "lf_fallback.jsonl")
            self.assertEqual(sink.active_backend, "jsonl_fallback")


if __name__ == "__main__":
    unittest.main()
