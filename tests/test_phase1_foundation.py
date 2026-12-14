"""Phase 1 verification tests: schema completeness, domain invariants, and gold eval dataset."""
from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from data.build_eval_set import build_cases, calc_refund, reference_penalty_percent
from src.domain.models import FailureMode, FareType, ServiceType, TriageAction

ROOT = Path(__file__).resolve().parent.parent


class Phase1SchemaTests(unittest.TestCase):
    def test_schema_contains_all_core_tables_and_pgvector(self) -> None:
        sql = (ROOT / "schema.sql").read_text(encoding="utf-8")
        self.assertIn("CREATE EXTENSION IF NOT EXISTS vector;", sql)
        for table in (
            "bookings",
            "fare_rules",
            "disruption_events",
            "payment_transactions",
            "policy_docs",
            "tickets",
            "triage_runs",
        ):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table}", sql)
        # Monetary amounts must use BIGINT (exact Toman), never FLOAT/REAL
        self.assertIn("total_paid_toman    BIGINT", sql)
        self.assertIn("computed_refund_toman   BIGINT", sql)


class Phase1EvalSetTests(unittest.TestCase):
    def test_exact_size_and_stratified_split(self) -> None:
        cases = build_cases()
        self.assertEqual(len(cases), 100)
        splits = Counter(c.split for c in cases)
        self.assertEqual(splits["dev"], 60)
        self.assertEqual(splits["heldout"], 40)

    def test_every_failure_mode_present_in_both_splits(self) -> None:
        cases = build_cases()
        for split in ("dev", "heldout"):
            modes = {c.failure_mode for c in cases if c.split == split}
            self.assertEqual(modes, set(FailureMode))

    def test_both_persian_and_finglish_and_both_channels_covered(self) -> None:
        cases = build_cases()
        langs = {c.language for c in cases}
        channels = {c.channel for c in cases}
        self.assertEqual(langs, {"fa", "finglish"})
        self.assertEqual(channels, {"in_app_chat", "phone_transcript"})

    def test_refund_math_invariants(self) -> None:
        # Voluntary charter = 100% penalty (0 refund), involuntary charter = 0% penalty (full refund)
        self.assertEqual(reference_penalty_percent(ServiceType.FLIGHT, FareType.CHARTER, 48, False), 100)
        self.assertEqual(reference_penalty_percent(ServiceType.FLIGHT, FareType.CHARTER, 48, True), 0)
        self.assertEqual(calc_refund(5_000_000, 40), 3_000_000)

        for c in build_cases():
            if c.expected_refund_toman is not None:
                self.assertIsNotNone(c.booking)
                self.assertGreaterEqual(c.expected_refund_toman, 0)
                self.assertLessEqual(c.expected_refund_toman, c.booking.total_paid_toman)
            if c.expected_action == TriageAction.NEED_INFO:
                self.assertIsNone(c.booking)

    def test_jsonl_files_exist_and_parse(self) -> None:
        dev_path = ROOT / "data" / "eval_dev.jsonl"
        held_path = ROOT / "data" / "eval_heldout.jsonl"
        self.assertTrue(dev_path.exists(), "Run `python3 -m data.build_eval_set` first")
        self.assertTrue(held_path.exists(), "Run `python3 -m data.build_eval_set` first")
        dev_rows = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line]
        held_rows = [json.loads(line) for line in held_path.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(dev_rows), 60)
        self.assertEqual(len(held_rows), 40)
        # Zero ID overlap between dev and heldout
        self.assertFalse({r["case_id"] for r in dev_rows} & {r["case_id"] for r in held_rows})


if __name__ == "__main__":
    unittest.main()
