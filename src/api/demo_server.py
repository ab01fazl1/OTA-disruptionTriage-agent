"""Zero-dependency local web server for demoing the SnappTrip Support Chat UI.

Usage:
    python3 -m src.api.demo_server --port 8000              # Uses LLM_BASE_URL / Ollama / Gemini
    python3 -m src.api.demo_server --port 8000 --offline    # Zero-network deterministic stub
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from src.api.app import UI_INDEX_PATH, TriageAPIService, create_default_service


def make_handler(service: TriageAPIService):
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_html(UI_INDEX_PATH.read_text(encoding="utf-8"))
                return
            if path == "/health":
                self._send_json(*service.health())
                return
            if path == "/v1/users":
                self._send_json(*service.list_users())
                return
            if path.startswith("/v1/users/") and path.endswith("/bookings"):
                uid = path[len("/v1/users/") : -len("/bookings")].strip("/")
                self._send_json(*service.user_bookings(uid))
                return
            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            if path == "/v1/tickets/triage":
                self._send_json(*service.triage_ticket(body))
                return
            if path == "/v1/mcp":
                self._send_json(*service.mcp_rpc(body))
                return
            self._send_json(404, {"error": f"Not found: {path}"})

        def log_message(self, fmt: str, *args) -> None:  # quiet clean request logs
            print(f"[demo] {self.address_string()} - {fmt % args}", flush=True)

    return _Handler


def main() -> None:
    p = argparse.ArgumentParser(prog="snapptrip-demo-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--offline", action="store_true", help="Use deterministic offline LLM stub (no API/Ollama needed)")
    args = p.parse_args()

    service = create_default_service(offline_llm=args.offline)
    _, health = service.health()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(
        f"SnappTrip Support Chat running at http://{args.host}:{args.port} "
        f"(model={health['model']}, db={health['db_backend']})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
