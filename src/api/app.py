"""FastAPI service layer for the SnappTrip Disruption & Refund Triage Agent.

Exposes:
  - GET  /                          -> Simple customer support chat web UI
  - GET  /health                    -> Service health, active model, DB backend, and MCP tool names
  - GET  /v1/users                  -> Demo/authenticated users from separate seed data / DB
  - GET  /v1/users/{user_id}/bookings -> Bookings (flight, hotel, train, bus) for a user_id
  - POST /v1/tickets/triage         -> Run bounded triage workflow (accepts user_id and/or booking_id_or_pnr)
  - POST /v1/mcp                    -> JSON-RPC 2.0 MCP endpoint over HTTP

Core request validation and dispatch live in `TriageAPIService` so unit tests and the
stdlib demo server run cleanly even without optional web packages installed.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.agent.workflow import TriageWorkflow
from src.db.postgres import create_booking_repository, load_seed_catalog

UI_INDEX_PATH = Path(__file__).resolve().parents[1] / "ui" / "index.html"


class TriageAPIService:
    """Framework-independent HTTP service logic (wrapped by FastAPI or stdlib server)."""

    def __init__(
        self,
        workflow: TriageWorkflow,
        db_backend: str = "in_memory",
        seed_path: Optional[Path] = None,
    ) -> None:
        self.workflow = workflow
        self.db_backend = db_backend
        self._seed_users, _ = load_seed_catalog(seed_path)

    def health(self) -> Tuple[int, Dict[str, Any]]:
        return 200, {
            "status": "ok",
            "service": "snapptrip-disruption-agent",
            "model": getattr(self.workflow.llm, "model", "unknown"),
            "db_backend": self.db_backend,
            "mcp_tools": [t["name"] for t in self.workflow.mcp.list_tools()],
        }

    def list_users(self) -> Tuple[int, Dict[str, Any]]:
        meta_by_id = {u["user_id"].upper(): u for u in self._seed_users}
        repo_uids = set(self.workflow.mcp.repo.list_users())
        all_uids = list(meta_by_id.keys()) + sorted(repo_uids - set(meta_by_id.keys()))
        users: List[Dict[str, Any]] = []
        for uid in all_uids:
            meta = meta_by_id.get(uid, {})
            bookings = self.workflow.mcp.repo.list_by_user_id(uid)
            users.append({
                "user_id": uid,
                "display_name": meta.get("display_name", uid),
                "suggested_prompt": meta.get("suggested_prompt", ""),
                "booking_count": len(bookings),
            })
        return 200, {"db_backend": self.db_backend, "users": users}

    def user_bookings(self, user_id: str) -> Tuple[int, Dict[str, Any]]:
        uid = (user_id or "").strip().upper()
        if not uid:
            return 400, {"error": "user_id is required"}
        bookings = self.workflow.mcp.repo.list_by_user_id(uid)
        serialized = []
        for b in bookings:
            d = asdict(b)
            d["service_type"] = b.service_type.value
            d["fare_type"] = b.fare_type.value
            serialized.append(d)
        return 200, {"user_id": uid, "bookings": serialized}

    def triage_ticket(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        message = str(body.get("message_text") or "").strip()
        if not message:
            return 400, {"error": "message_text is required and cannot be empty"}
        ticket_id = str(body.get("ticket_id") or f"TKT-{uuid.uuid4().hex[:8]}")
        booking_ref = body.get("booking_id_or_pnr")
        user_id = body.get("user_id")
        result = self.workflow.run(
            ticket_id=ticket_id,
            message_text=message,
            booking_id_or_pnr=str(booking_ref) if booking_ref else None,
            user_id=str(user_id) if user_id else None,
        )
        payload = result.to_dict()
        api_ingress = {
            "step": "API Request Received",
            "component": "POST /v1/tickets/triage -> src.api.app.TriageAPIService.triage_ticket()",
            "function": "POST /v1/tickets/triage -> src.api.app.TriageAPIService.triage_ticket()",
            "category": "api",
            "description": "Validated incoming HTTP JSON payload, assigned ticket_id, and dispatched to TriageWorkflow.run().",
            "status": "ok",
            "offset_ms": 0,
            "duration_ms": 0,
            "input": {"http_method": "POST", "path": "/v1/tickets/triage", "body": body},
            "output": {"ticket_id": ticket_id, "user_id": user_id, "booking_id_or_pnr": booking_ref},
        }
        api_egress = {
            "step": "API Response Returned",
            "component": "src.api.app.TriageAPIService.triage_ticket() -> HTTP 200 OK",
            "function": "src.api.app.TriageAPIService.triage_ticket() -> HTTP 200 OK",
            "category": "api",
            "description": "Serialized TriageResult JSON and returned HTTP 200 OK to the chat client.",
            "status": "ok",
            "offset_ms": payload["latency_ms"],
            "duration_ms": 0,
            "input": {"action": payload["action"], "queue": payload["queue"], "guardrail_passed": payload["guardrail_passed"]},
            "output": {"http_status": 200, "reply_fa": payload["reply_fa"], "total_latency_ms": payload["latency_ms"]},
        }
        payload["execution_trace"] = [api_ingress] + list(payload.get("execution_trace") or []) + [api_egress]
        return 200, payload

    def mcp_rpc(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not isinstance(body, dict) or "method" not in body:
            return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        return 200, self.workflow.mcp.handle_rpc(body)


def create_default_service(offline_llm: bool = False) -> TriageAPIService:
    """Build a ready-to-run service backed by PostgreSQL (if configured) or separate JSON seed data."""
    import os

    from src.eval.baselines import GroundedTemplateLLM
    from src.llm.client import OpenAICompatibleClient
    from src.mcp.server import SnappTripMCPServer
    from src.ops.cache import InMemoryTTLCache, RedisTTLCache
    from src.ops.telemetry import LangfuseTelemetrySink

    repo, db_backend = create_booking_repository()
    llm = GroundedTemplateLLM() if offline_llm else OpenAICompatibleClient.from_env()
    cache = InMemoryTTLCache()
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        try:
            cache = RedisTTLCache(redis_url)
        except Exception:
            cache = InMemoryTTLCache()

    workflow = TriageWorkflow(
        mcp_server=SnappTripMCPServer(repo),
        llm_client=llm,
        cache=cache,
        telemetry=LangfuseTelemetrySink(),
    )
    return TriageAPIService(workflow=workflow, db_backend=db_backend)


def create_fastapi_app(workflow: Optional[TriageWorkflow] = None):
    """Build the FastAPI ASGI application (requires `fastapi` installed)."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    if workflow is None:
        service = create_default_service(offline_llm=False)
    else:
        service = TriageAPIService(workflow)

    app = FastAPI(title="SnappTrip Disruption & Refund Triage Agent", version="0.4.0")

    class TriageRequest(BaseModel):
        ticket_id: Optional[str] = None
        user_id: Optional[str] = None
        message_text: str
        booking_id_or_pnr: Optional[str] = None

    @app.get("/", response_class=HTMLResponse)
    def get_chat_ui() -> HTMLResponse:
        return HTMLResponse(UI_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def get_health() -> Dict[str, Any]:
        _, payload = service.health()
        return payload

    @app.get("/v1/users")
    def get_users() -> Dict[str, Any]:
        _, payload = service.list_users()
        return payload

    @app.get("/v1/users/{user_id}/bookings")
    def get_user_bookings(user_id: str) -> Dict[str, Any]:
        status, payload = service.user_bookings(user_id)
        if status != 200:
            raise HTTPException(status_code=status, detail=payload.get("error", "Bad Request"))
        return payload

    @app.post("/v1/tickets/triage")
    def post_triage(req: TriageRequest) -> Dict[str, Any]:
        status, payload = service.triage_ticket(req.model_dump())
        if status != 200:
            raise HTTPException(status_code=status, detail=payload.get("error", "Bad Request"))
        return payload

    @app.post("/v1/mcp")
    def post_mcp(req: Dict[str, Any]) -> Dict[str, Any]:
        status, payload = service.mcp_rpc(req)
        if status != 200:
            raise HTTPException(status_code=status, detail=payload)
        return payload

    return app
