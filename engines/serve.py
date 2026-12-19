# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Lightweight OpenAI-compatible local inference server / proxy for ai-hub.

Exposes:
- GET  /healthz
- GET  /v1/models
- POST /v1/chat/completions

Can proxy to an Ollama / vLLM / llama-server upstream (`--upstream-url`) with
optional Bearer token authentication and request payload size caps.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_MAX_BODY_BYTES = 1_048_576  # 1 MiB


def _check_bearer(auth_header: str, expected_token: str) -> bool:
    if not expected_token:
        return True
    if not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, expected_token)


def make_handler(model_name: str, upstream_url: str = "", api_token: str = "") -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send_json(200, {"ok": True, "model": model_name, "upstream": bool(upstream_url)})
                return
            if not _check_bearer(self.headers.get("Authorization", ""), api_token):
                self._send_json(401, {"error": "Unauthorized"})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "ai-hub"}]},
                )
                return
            self._send_json(404, {"error": "Not Found"})

        def do_POST(self) -> None:
            if not _check_bearer(self.headers.get("Authorization", ""), api_token):
                self._send_json(401, {"error": "Unauthorized"})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "Not Found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return
            if length <= 0 or length > _MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Payload must be 1..{_MAX_BODY_BYTES} bytes"})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                self._send_json(400, {"error": "messages list is required"})
                return
            payload.setdefault("model", model_name)

            if upstream_url:
                req = urllib.request.Request(
                    f"{upstream_url.rstrip('/')}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    self._send_json(200, data)
                except urllib.error.HTTPError as exc:
                    exc.close()
                    self._send_json(502, {"error": f"Upstream HTTP {exc.code}"})
                except Exception:
                    self._send_json(502, {"error": "Upstream inference error"})
                return

            self._send_json(
                503,
                {"error": "No --upstream-url configured (start Ollama/llama-server/vLLM and pass --upstream-url)"},
            )

    return _Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ai-hub OpenAI-compatible local inference server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--model", default=os.environ.get("AI_HUB_SERVE_MODEL", "ai-hub-local"))
    p.add_argument("--upstream-url", default=os.environ.get("AI_HUB_UPSTREAM_URL", ""))
    p.add_argument("--api-token", default=os.environ.get("AI_HUB_SERVE_TOKEN", ""))
    args = p.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.model, args.upstream_url, args.api_token))
    print(f"[ai-hub serve] listening on http://{args.host}:{args.port} (model={args.model})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
