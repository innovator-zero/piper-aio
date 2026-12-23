from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from autodagger.services.monitor import LiveState, _jpeg, _to_hwc_uint8

DASHBOARD_HTML = (Path(__file__).parent / "static/dashboard.html").read_text(encoding="utf-8")


def dashboard_handler(state: LiveState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/api/state"):
                self._send(json.dumps(state.snapshot(), ensure_ascii=False).encode(), "application/json")
            elif self.path.startswith("/frame.jpg"):
                with state.lock:
                    image = state.preview
                if image is None:
                    self.send_error(404, "No camera frame yet")
                else:
                    self._send(_jpeg(_to_hwc_uint8(image), quality=90), "image/jpeg")
            elif self.path == "/" or self.path.startswith("/?"):
                self._send(DASHBOARD_HTML.encode(), "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path == "/api/reset":
                state.reset()
                self._send(b'{"ok":true}', "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler
