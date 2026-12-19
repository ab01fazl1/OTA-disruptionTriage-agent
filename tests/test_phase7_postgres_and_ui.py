"""Phase 7 tests: separate seed data, PostgresBookingRepository, user_id lookup, and chat UI."""
from __future__ import annotations

import unittest
from pathlib import Path

from src.agent.workflow import TriageWorkflow
from src.api.app import UI_INDEX_PATH, TriageAPIService, create_default_service
from src.db.postgres import (
    DEFAULT_SEED_JSON,
    PostgresBookingRepository,
    create_booking_repository,
    load_seed_catalog,
)
from src.domain.models import EscalationQueue, ServiceType, TriageAction
from src.eval.baselines import GroundedTemplateLLM
from src.mcp.server import BookingRepository, SnappTripMCPServer

ROOT = Path(__file__).resolve().parents[1]


class _FakeCursor:
    def __init__(self, rows):
        self._rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params):
        self.executed.append((sql, params))

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self.cur = _FakeCursor(rows)
        self.closed = False

    def cursor(self):
        return self.cur

    def close(self):
        self.closed = True


class TestPostgresAndChatUI(unittest.TestCase):
    def test_seed_data_files_are_separate_from_src(self) -> None:
        self.assertTrue((ROOT / "data" / "seed_bookings.sql").exists())
        self.assertTrue(DEFAULT_SEED_JSON.exists())
        users, bookings = load_seed_catalog()
        self.assertGreaterEqual(len(users), 6)
        service_types = {b.service_type for b in bookings}
        self.assertEqual(
            service_types,
            {ServiceType.FLIGHT, ServiceType.HOTEL, ServiceType.TRAIN, ServiceType.BUS},
        )

    def test_postgres_booking_repository_maps_rows_by_user_id_and_pnr(self) -> None:
        sample_row = (
            "ST-FL-9101", "STF101", "USR-101", "flight", "charter",
            "Mahan Air", 4800000, 3.0, "confirmed", True, 150, False, False, True,
        )
        conns = []

        def fake_connect(_dsn: str):
            c = _FakeConn([sample_row])
            conns.append(c)
            return c

        repo = PostgresBookingRepository("postgresql://demo", connect_fn=fake_connect)
        b = repo.find_latest_by_user_id("USR-101")
        self.assertIsNotNone(b)
        assert b is not None
        self.assertEqual(b.booking_id, "ST-FL-9101")
        self.assertEqual(b.user_id, "USR-101")
        self.assertEqual(b.delay_minutes, 150)
        self.assertTrue(conns[0].closed)

        b2 = repo.find("STF101")
        self.assertIsNotNone(b2)
        assert b2 is not None
        self.assertEqual(b2.total_paid_toman, 4800000)

    def test_user_id_resolves_flight_hotel_train_bus_without_pnr(self) -> None:
        service = create_default_service(offline_llm=True)

        # USR-101: delayed charter flight (150m -> involuntary waiver, 4,800,000 Toman)
        code, res1 = service.triage_ticket({
            "user_id": "USR-101",
            "message_text": "سلام پروازم تاخیر خورده چقدر برمیگرده؟",
        })
        self.assertEqual(code, 200)
        self.assertEqual(res1["booking_ref"], "ST-FL-9101")
        self.assertEqual(res1["action"], TriageAction.AUTO_REPLY.value)
        self.assertEqual(res1["refund_toman"], 4800000)
        self.assertEqual(res1["penalty_percent"], 0)

        # USR-104: double-charged train ticket -> finance_reconciliation
        _, res2 = service.triage_ticket({
            "user_id": "USR-104",
            "message_text": "دو بار پول بلیت قطار کم شده!",
        })
        self.assertEqual(res2["booking_ref"], "ST-TR-9104")
        self.assertEqual(res2["action"], TriageAction.ESCALATE.value)
        self.assertEqual(res2["queue"], EscalationQueue.FINANCE_RECONCILIATION.value)

        # USR-106: bus cancellation 5h before departure -> 10% penalty, 720,000 Toman
        _, res3 = service.triage_ticket({
            "user_id": "USR-106",
            "message_text": "میخوام بلیت اتوبوسم رو کنسل کنم",
        })
        self.assertEqual(res3["booking_ref"], "ST-BS-9106")
        self.assertEqual(res3["refund_toman"], 720000)
        self.assertEqual(res3["penalty_percent"], 10)

        # USR-999: guest with no booking -> NEED_INFO
        _, res4 = service.triage_ticket({
            "user_id": "USR-999",
            "message_text": "میخوام بلیتم رو کنسل کنم",
        })
        self.assertEqual(res4["action"], TriageAction.NEED_INFO.value)

    def test_chat_ui_and_user_endpoints_exist(self) -> None:
        self.assertTrue(UI_INDEX_PATH.exists())
        html = UI_INDEX_PATH.read_text(encoding="utf-8")
        self.assertIn("/v1/tickets/triage", html)
        self.assertIn("user_id", html)

        service = create_default_service(offline_llm=True)
        code, users_payload = service.list_users()
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(users_payload["users"]), 6)

        code2, bookings_payload = service.user_bookings("USR-102")
        self.assertEqual(code2, 200)
        self.assertEqual(bookings_payload["bookings"][0]["service_type"], "hotel")
        self.assertIn("inspectorPanel", html)
        self.assertIn("execution_trace", html)

    def test_execution_trace_captures_inputs_outputs_and_fallback(self) -> None:
        from src.llm.client import ScriptedLLM

        _, bookings = load_seed_catalog()
        wf = TriageWorkflow(
            mcp_server=SnappTripMCPServer(BookingRepository(bookings)),
            llm_client=ScriptedLLM([
                "مبلغ 9,999,999 تومان برمی‌گردد.",
                "هنوز هم مبلغ 9,999,999 تومان برمی‌گردد.",
            ]),
        )
        service = TriageAPIService(wf)
        code, payload = service.triage_ticket({
            "ticket_id": "TKT-TRACE",
            "message_text": "پروازم تاخیر خورده چقدر برمیگرده؟",
            "user_id": "USR-101",
        })
        self.assertEqual(code, 200)
        self.assertTrue(payload["fallback_triggered"])
        trace = payload["execution_trace"]
        categories = [s["category"] for s in trace]
        self.assertEqual(categories[0], "api")
        self.assertEqual(categories[-1], "api")
        for expected_cat in ("workflow", "db", "policy", "rag", "llm", "guardrail", "fallback"):
            self.assertIn(expected_cat, categories)
        # Verify LLM call logs full messages_sent and raw_draft_fa, and guardrail logs extracted ints
        llm_steps = [s for s in trace if s["category"] == "llm"]
        self.assertEqual(len(llm_steps), 2)
        self.assertIn("messages_sent", llm_steps[0]["input"])
        self.assertIn("raw_draft_fa", llm_steps[0]["output"])
        guardrail_steps = [s for s in trace if s["category"] == "guardrail"]
        self.assertEqual(len(guardrail_steps), 2)
        self.assertFalse(guardrail_steps[0]["output"]["passed"])
        self.assertIn(9999999, guardrail_steps[0]["output"]["extracted_integers"])

    def test_greeting_only_message_does_not_triage_booking_issue(self) -> None:
        from src.llm.client import ScriptedLLM

        _, bookings = load_seed_catalog()
        for greeting in ("hello", "Hi!", "سلام", "سلام وقت بخیر"):
            wf_g = TriageWorkflow(
                mcp_server=SnappTripMCPServer(BookingRepository(bookings)),
                llm_client=ScriptedLLM([
                    "سلام! وقت بخیر. چطور می‌توانم در مورد سفر یا رزروتان کمکتان کنم؟",
                ]),
            )
            code, payload = TriageAPIService(wf_g).triage_ticket({
                "user_id": "USR-103",
                "message_text": greeting,
            })
            self.assertEqual(code, 200)
            self.assertEqual(payload["action"], TriageAction.NEED_INFO.value)
            self.assertEqual(payload["reason_code"], "greeting_awaiting_issue")
            self.assertIsNone(payload["refund_toman"])
            self.assertTrue(payload["guardrail_passed"])
            self.assertEqual(payload["policy_doc_ids"], [])


if __name__ == "__main__":
    unittest.main()
