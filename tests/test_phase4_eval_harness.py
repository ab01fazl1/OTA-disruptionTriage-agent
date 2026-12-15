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


if __name__ == "__main__":
    unittest.main()
