"""Spec-compliant MCP (Model Context Protocol) tool server for SnappTrip triage.

Exposes deterministic internal operations via JSON-RPC 2.0 (`initialize`, `tools/list`,
`tools/call`) and direct Python dispatch so LangGraph, FastAPI, and external MCP clients
share the exact same tool schemas and execution boundary.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Callable, Dict, Iterable, List, Optional

from src.domain.models import BookingSnapshot
from src.policy.engine import calculate_refund, evaluate_policy, is_involuntary
from src.rag.policy_store import PolicyStore


class BookingRepository:
    """In-memory booking lookup repository (PostgreSQL adapter plugs into the same interface)."""

    def __init__(self, bookings: Iterable[BookingSnapshot] = ()) -> None:
        self._by_id: Dict[str, BookingSnapshot] = {}
        self._by_pnr: Dict[str, BookingSnapshot] = {}
        self._by_user: Dict[str, List[BookingSnapshot]] = {}
        for b in bookings:
            self.add(b)

    def add(self, booking: BookingSnapshot) -> None:
        self._by_id[booking.booking_id.upper()] = booking
        if booking.pnr:
            self._by_pnr[booking.pnr.upper()] = booking
        if booking.user_id:
            uid = booking.user_id.upper()
            self._by_user.setdefault(uid, []).append(booking)

    def find(self, booking_id_or_pnr: str) -> Optional[BookingSnapshot]:
        key = (booking_id_or_pnr or "").strip().upper()
        if not key:
            return None
        return self._by_id.get(key) or self._by_pnr.get(key)

    def list_by_user_id(self, user_id: str) -> List[BookingSnapshot]:
        uid = (user_id or "").strip().upper()
        return list(self._by_user.get(uid, []))

    def find_latest_by_user_id(self, user_id: str) -> Optional[BookingSnapshot]:
        items = self.list_by_user_id(user_id)
        return items[0] if items else None

    def list_users(self) -> List[str]:
        return sorted(self._by_user.keys())


def _booking_to_dict(b: BookingSnapshot) -> Dict[str, Any]:
    d = asdict(b)
    d["service_type"] = b.service_type.value
    d["fare_type"] = b.fare_type.value
    return d


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "get_booking",
        "description": "Retrieve full booking details by SnappTrip booking_id (e.g. ST-FL-9000) or PNR (e.g. STF100).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "booking_id_or_pnr": {"type": "string", "description": "Booking ID or PNR/voucher code"},
            },
            "required": ["booking_id_or_pnr"],
        },
    },
    {
        "name": "get_disruption_status",
        "description": "Check live disruption, delay, or supplier overbooking status for a booking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "booking_id_or_pnr": {"type": "string", "description": "Booking ID or PNR/voucher code"},
            },
            "required": ["booking_id_or_pnr"],
        },
    },
    {
        "name": "calculate_refund",
        "description": "Compute exact integer-Toman refund and penalty percentage using SnappTrip's deterministic Policy Engine.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "booking_id_or_pnr": {"type": "string", "description": "Booking ID or PNR/voucher code"},
            },
            "required": ["booking_id_or_pnr"],
        },
    },
    {
        "name": "get_user_bookings",
        "description": "Retrieve bookings (flight, hotel, train, bus) associated with a logged-in SnappTrip user_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "Authenticated user ID from app/web session"},
            },
            "required": ["user_id"],
        },
    },
    {
        "name": "evaluate_ticket_policy",
        "description": "Run deterministic triage rules on a customer message and optional booking reference or user_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "message_text": {"type": "string", "description": "Customer message in Persian or Finglish"},
                "booking_id_or_pnr": {"type": "string", "description": "Optional booking ID or PNR"},
                "user_id": {"type": "string", "description": "Optional authenticated user_id for automatic booking lookup"},
            },
            "required": ["message_text"],
        },
    },
    {
        "name": "search_policies",
        "description": "Search SnappTrip Persian policy documents (wallet 24h/72h payout, charter rules, hotel overbooking).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Persian or Finglish policy search query"},
                "top_k": {"type": "integer", "description": "Maximum number of policy hits (1-5)", "default": 3},
            },
            "required": ["query"],
        },
    },
]


class SnappTripMCPServer:
    """MCP server exposing SnappTrip's deterministic tools over JSON-RPC 2.0 or direct calls."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, repo: BookingRepository, policy_store: Optional[PolicyStore] = None) -> None:
        self.repo = repo
        self.policy_store = policy_store or PolicyStore()
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "get_booking": self._tool_get_booking,
            "get_user_bookings": self._tool_get_user_bookings,
            "get_disruption_status": self._tool_get_disruption_status,
            "calculate_refund": self._tool_calculate_refund,
            "evaluate_ticket_policy": self._tool_evaluate_ticket_policy,
            "search_policies": self._tool_search_policies,
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        return list(TOOL_DEFINITIONS)

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            return {"error": f"Unknown tool: {name}", "available_tools": sorted(self._handlers)}
        try:
            return handler(arguments or {})
        except Exception as exc:
            return {"error": f"Tool {name} failed: {exc}"}

    def handle_rpc(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a single MCP JSON-RPC 2.0 request."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "serverInfo": {"name": "snapptrip-disruption-mcp", "version": "0.2.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            payload = self.call_tool(tool_name, tool_args)
            is_err = "error" in payload
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": is_err,
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    # --- Tool implementations ---

    def _lookup_or_error(self, ref: str) -> tuple[Optional[BookingSnapshot], Optional[Dict[str, Any]]]:
        booking = self.repo.find(ref)
        if booking is None:
            return None, {"error": f"Booking not found for reference: {ref!r}"}
        return booking, None

    def _tool_get_booking(self, args: Dict[str, Any]) -> Dict[str, Any]:
        booking, err = self._lookup_or_error(str(args.get("booking_id_or_pnr", "")))
        return err if err else {"booking": _booking_to_dict(booking)}

    def _tool_get_disruption_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        booking, err = self._lookup_or_error(str(args.get("booking_id_or_pnr", "")))
        if err:
            return err
        return {
            "booking_id": booking.booking_id,
            "pnr": booking.pnr,
            "status": booking.status,
            "involuntary_disruption": is_involuntary(booking),
            "delay_minutes": booking.delay_minutes,
            "duplicate_charge_detected": booking.duplicate_charge_detected,
        }

    def _tool_calculate_refund(self, args: Dict[str, Any]) -> Dict[str, Any]:
        booking, err = self._lookup_or_error(str(args.get("booking_id_or_pnr", "")))
        if err:
            return err
        return {"quote": asdict(calculate_refund(booking))}

    def _tool_get_user_bookings(self, args: Dict[str, Any]) -> Dict[str, Any]:
        uid = str(args.get("user_id", "") or "").strip()
        if not uid:
            return {"error": "user_id is required"}
        bookings = self.repo.list_by_user_id(uid)
        return {"user_id": uid, "bookings": [_booking_to_dict(b) for b in bookings]}

    def _tool_evaluate_ticket_policy(self, args: Dict[str, Any]) -> Dict[str, Any]:
        msg = str(args.get("message_text", ""))
        ref = str(args.get("booking_id_or_pnr", "") or "").strip()
        uid = str(args.get("user_id", "") or "").strip()
        booking = self.repo.find(ref) if ref else None
        if booking is None and uid:
            booking = self.repo.find_latest_by_user_id(uid)
        dec = evaluate_policy(msg, booking)
        return {
            "action": dec.action.value,
            "queue": dec.queue.value,
            "reason_code": dec.reason_code,
            "resolved_booking_id": booking.booking_id if booking else None,
            "resolved_service_type": booking.service_type.value if booking else None,
            "required_facts": dec.required_facts,
            "refund_quote": asdict(dec.refund_quote) if dec.refund_quote else None,
        }

    def _tool_search_policies(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query", ""))
        top_k = min(5, max(1, int(args.get("top_k", 3))))
        hits = self.policy_store.search(query, top_k=top_k)
        return {"hits": [asdict(h) for h in hits]}
