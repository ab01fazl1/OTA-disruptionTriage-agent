"""Unit tests for Phase 2 Commit 2.2: Persian PolicyStore RAG and MCP Tool Server."""
from __future__ import annotations

import json
import unittest

from src.domain.models import BookingSnapshot, FareType, ServiceType
from src.mcp.server import BookingRepository, SnappTripMCPServer
from src.rag.policy_store import PolicyStore, normalize_persian


class PolicyStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = PolicyStore()

    def test_persian_normalization(self) -> None:
        self.assertEqual(normalize_persian("كارت بانكي ۲۴ ساعته"), "کارت بانکی 24 ساعته")
        self.assertEqual(normalize_persian("اسنپ\u200cتریپ"), "اسنپ تریپ")

    def test_wallet_payout_retrieval_persian_and_finglish(self) -> None:
        fa_hits = self.store.search("برداشت از کیف پول به کارت بانکی دیگر چقدر طول میکشه؟", top_k=2)
        self.assertEqual(fa_hits[0].doc_id, "POL-WALLET-01")

        finglish_hits = self.store.search("bardasht az wallet be ye kart dige", top_k=2)
        self.assertEqual(finglish_hits[0].doc_id, "POL-WALLET-01")

    def test_charter_involuntary_and_overbooking_retrieval(self) -> None:
        delay_hits = self.store.search("پرواز دو ساعت تاخیر داره لغو توسط ایرلاین", top_k=2)
        self.assertEqual(delay_hits[0].doc_id, "POL-FLIGHT-INVOL-02")

        hotel_hits = self.store.search("هتل اوربوک شده و تکمیل ظرفیت اعلام کرده", top_k=2)
        self.assertEqual(hotel_hits[0].doc_id, "POL-HOTEL-OVERBOOK-05")


class MCPServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.booking = BookingSnapshot(
            booking_id="ST-FL-9000",
            pnr="STF100",
            service_type=ServiceType.FLIGHT,
            fare_type=FareType.CHARTER,
            supplier_name="ماهان",
            total_paid_toman=4_800_000,
            hours_until_departure=6.0,
            status="cancelled_by_supplier",
            involuntary_disruption=True,
        )
        self.server = SnappTripMCPServer(BookingRepository([self.booking]))

    def test_rpc_initialize_and_list_tools(self) -> None:
        init_resp = self.server.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "snapptrip-disruption-mcp")

        list_resp = self.server.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(
            names,
            {
                "get_booking",
                "get_user_bookings",
                "get_disruption_status",
                "calculate_refund",
                "evaluate_ticket_policy",
                "search_policies",
            },
        )

    def test_rpc_calculate_refund_by_pnr(self) -> None:
        resp = self.server.handle_rpc({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "calculate_refund", "arguments": {"booking_id_or_pnr": "stf100"}},
        })
        self.assertFalse(resp["result"]["isError"])
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(payload["quote"]["penalty_percent"], 0)
        self.assertEqual(payload["quote"]["refund_toman"], 4_800_000)

    def test_rpc_missing_booking_and_unknown_tool_return_error(self) -> None:
        missing = self.server.handle_rpc({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "get_booking", "arguments": {"booking_id_or_pnr": "NOPE"}},
        })
        self.assertTrue(missing["result"]["isError"])

        unknown = self.server.handle_rpc({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "delete_database", "arguments": {}},
        })
        self.assertTrue(unknown["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
