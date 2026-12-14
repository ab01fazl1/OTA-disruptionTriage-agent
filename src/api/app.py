"""FastAPI service layer for the SnappTrip Disruption & Refund Triage Agent.

Exposes:
  - GET  /health              -> service health, active model, and MCP tool names
  - POST /v1/tickets/triage   -> run bounded triage workflow on a Persian/Finglish ticket
  - POST /v1/mcp              -> JSON-RPC 2.0 MCP endpoint over HTTP

Core request validation and dispatch live in `TriageAPIService` so unit tests run cleanly
even without optional web packages installed, while `create_fastapi_app()` wires the full
FastAPI ASGI app for uvicorn / Docker deployment.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, Optional, Tuple

from src.agent.workflow import TriageWorkflow


class TriageAPIService:
    """Framework-independent HTTP service logic (wrapped by FastAPI in production)."""

    def __init__(self, workflow: TriageWorkflow) -> None:
        self.workflow = workflow

    def health(self) -> Tuple[int, Dict[str, Any]]:
        return 200, {
            "status": "ok",
            "service": "snapptrip-disruption-agent",
            "model": getattr(self.workflow.llm, "model", "unknown"),
            "mcp_tools": [t["name"] for t in self.workflow.mcp.list_tools()],
        }

    def triage_ticket(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        message = str(body.get("message_text") or "").strip()
        if not message:
            return 400, {"error": "message_text is required and cannot be empty"}
        ticket_id = str(body.get("ticket_id") or f"TKT-{uuid.uuid4().hex[:8]}")
        booking_ref = body.get("booking_id_or_pnr")
        result = self.workflow.run(
            ticket_id=ticket_id,
            message_text=message,
            booking_id_or_pnr=str(booking_ref) if booking_ref else None,
        )
        return 200, result.to_dict()

    def mcp_rpc(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not isinstance(body, dict) or "method" not in body:
            return 400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        return 200, self.workflow.mcp.handle_rpc(body)


def create_fastapi_app(workflow: Optional[TriageWorkflow] = None):
    """Build the FastAPI ASGI application (requires `fastapi` installed)."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    if workflow is None:
        from src.llm.client import OpenAICompatibleClient
        from src.mcp.server import BookingRepository, SnappTripMCPServer

        workflow = TriageWorkflow(
            mcp_server=SnappTripMCPServer(BookingRepository()),
            llm_client=OpenAICompatibleClient.from_env(),
        )

    service = TriageAPIService(workflow)
    app = FastAPI(title="SnappTrip Disruption & Refund Triage Agent", version="0.3.0")

    class TriageRequest(BaseModel):
        ticket_id: Optional[str] = None
        message_text: str
        booking_id_or_pnr: Optional[str] = None

    @app.get("/health")
    def get_health() -> Dict[str, Any]:
        _, payload = service.health()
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
