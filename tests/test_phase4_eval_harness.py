"""Unit tests for Phase 4: automated eval harness and 3-system benchmark comparison."""
from __future__ import annotations

import unittest

from src.eval.runner import load_split, render_markdown_table, run_benchmark


class Phase4EvalHarnessTests(unittest.TestCase):
    def test_heldout_split_loads_40_cases(self) -> None:
        cases = load_split("heldout")
        self.assertEqual(len(cases), 40)

    def test_hybrid_strictly_outperforms_baselines_on_heldout(self) -> None:
        results = run_benchmark(split="heldout", backend="offline")
        self.assertEqual(len(results), 3)
        naive, rag, hybrid = results

        # Hybrid MCP + Guardrail hits all target bars on held-out cases
        self.assertEqual(hybrid.refund_math_exactness, 1.0)
        self.assertGreaterEqual(hybrid.action_accuracy, 0.90)
        self.assertEqual(hybrid.hallucination_rate, 0.0)

        # Strictly beats naive and RAG-only baselines
        self.assertGreater(hybrid.action_accuracy, naive.action_accuracy)
        self.assertGreater(hybrid.refund_math_exactness, rag.refund_math_exactness)
        self.assertLess(hybrid.hallucination_rate, naive.hallucination_rate)

    def test_markdown_table_contains_all_systems_and_metrics(self) -> None:
        results = run_benchmark(split="heldout", backend="offline", limit=10)
        md = render_markdown_table(results)
        self.assertIn("1_naive_prompt_offline", md)
        self.assertIn("2_rag_only_offline", md)
        self.assertIn("3_hybrid_mcp_guardrail", md)
        self.assertIn("Refund Math", md)
        self.assertIn("Hallucination", md)
        self.assertIn("Retries", md)
        self.assertIn("Fallbacks", md)

    def test_guardrail_retry_and_fallback_rates_are_tracked(self) -> None:
        from src.eval.baselines import HybridMCPSystem
        from src.eval.runner import evaluate_system
        from src.llm.client import ScriptedLLM

        cases = load_split("heldout")[:2]
        # Case 1 (FD-013, refund 2,400,000, penalty 0%): attempt 1 hallucinates -> attempt 2 repairs
        # Case 2 (FD-014, refund 960,000, penalty 60%): both attempts hallucinate -> fail-safe fallback
        scripted = ScriptedLLM([
            "مبلغ 9,999,999 تومان برمی‌گردد.",
            "با جریمه 0 درصد مبلغ 2,400,000 تومان قابل استرداد است.",
            "مبلغ 5,000,000 تومان برمی‌گردد.",
            "باز هم مبلغ 5,000,000 تومان برمی‌گردد.",
        ])
        metrics = evaluate_system(HybridMCPSystem(scripted), cases)
        self.assertEqual(metrics.guardrail_retry_rate, 1.0)
        self.assertEqual(metrics.fallback_rate, 0.5)

    def test_client_pacing_and_retry_after_header(self) -> None:
        import urllib.error
        from email.message import Message
        from src.llm.client import OpenAICompatibleClient

        slept = []
        now = [10.0]

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(s: float) -> None:
            slept.append(s)
            now[0] += s

        client = OpenAICompatibleClient(
            min_interval_s=4.0,
            backoff_s=1.0,
            sleep_fn=fake_sleep,
            clock_fn=fake_clock,
        )
        client._pace()
        now[0] += 1.5
        client._pace()
        self.assertEqual(slept, [2.5])

        hdrs = Message()
        hdrs["Retry-After"] = "7"
        exc = urllib.error.HTTPError("http://x", 429, "Too Many Requests", hdrs, None)
        self.assertEqual(client._retry_delay(exc, attempt=0), 7.0)

    def test_client_retries_remote_disconnected(self) -> None:
        import http.client
        import json
        from unittest.mock import patch
        from src.llm.client import OpenAICompatibleClient

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps({
                    "model": "test-model",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                }).encode("utf-8")

        calls = {"n": 0}

        def flaky_urlopen(req, timeout=60.0):
            calls["n"] += 1
            if calls["n"] == 1:
                raise http.client.RemoteDisconnected("Remote end closed connection without response")
            return _FakeResp()

        client = OpenAICompatibleClient(max_retries=2, backoff_s=0.0, sleep_fn=lambda _: None)
        with patch("urllib.request.urlopen", side_effect=flaky_urlopen):
            resp = client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.content, "ok")
        self.assertEqual(calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
