# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Lightweight OpenAI-compatible local inference server / proxy for ai-hub.

Exposes:
- GET  /healthz
- GET  /v1/models
- POST /v1/chat/completions  (supports both JSON and SSE stream: true)

Features:
- Constant-time Bearer token authentication
- Bounded concurrency semaphore (returns 503 Retry-After: 2 under saturation)
- Persistent HTTP keep-alive session to upstream (Ollama / vLLM / llama-server)
- Socket read timeouts and 1 MiB body size cap
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_MAX_BODY_BYTES = 1_048_576  # 1 MiB
_SOCKET_READ_TIMEOUT_SEC = 30.0
_UPSTREAM_CONNECT_TIMEOUT_SEC = 5.0
_UPSTREAM_READ_TIMEOUT_SEC = 120.0

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None


def _check_bearer(auth_header: str, expected_token: str) -> bool:
    if not expected_token:
        return True
    if not auth_header.startswith("Bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, expected_token)


def make_handler(
    model_name: str,
    upstream_url: str = "",
    api_token: str = "",
    max_concurrent: int = 4,
) -> type[BaseHTTPRequestHandler]:
    limit = max(1, int(max_concurrent))
    semaphore = threading.BoundedSemaphore(limit)
    session_local = threading.local()

    def _get_session() -> Any:
        if _requests is None:
            return None
        sess = getattr(session_local, "session", None)
        if sess is None:
            sess = _requests.Session()
            adapter = _requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=max(8, limit * 2))
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            session_local.session = sess
        return sess

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_json(self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send_json(
                    200,
                    {"ok": True, "model": model_name, "upstream": bool(upstream_url), "max_concurrent": limit},
                )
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

        def _proxy_upstream(self, payload: dict[str, Any], stream: bool) -> None:
            target = f"{upstream_url.rstrip('/')}/v1/chat/completions"
            sess = _get_session()
            if sess is not None:
                resp = sess.post(
                    target,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=(_UPSTREAM_CONNECT_TIMEOUT_SEC, _UPSTREAM_READ_TIMEOUT_SEC),
                    stream=stream,
                    allow_redirects=False,
                )
                try:
                    if resp.status_code >= 400:
                        self._send_json(502, {"error": f"Upstream HTTP {resp.status_code}"})
                        return
                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.end_headers()
                        for chunk in resp.iter_content(chunk_size=None):
                            if not chunk:
                                continue
                            try:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                break
                        return
                    self._send_json(200, resp.json())
                finally:
                    resp.close()
                return

            req = urllib.request.Request(
                target,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=_UPSTREAM_READ_TIMEOUT_SEC) as resp:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            break
                    return
                data = json.loads(resp.read().decode("utf-8"))
            self._send_json(200, data)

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

            try:
                self.connection.settimeout(_SOCKET_READ_TIMEOUT_SEC)
                raw = self.rfile.read(length)
            except TimeoutError:
                self._send_json(408, {"error": "Request body read timed out"})
                return

            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                self._send_json(400, {"error": "messages list is required"})
                return
            payload.setdefault("model", model_name)
            stream = bool(payload.get("stream", False))

            if not upstream_url:
                self._send_json(
                    503,
                    {"error": "No --upstream-url configured (start Ollama/llama-server/vLLM and pass --upstream-url)"},
                )
                return

            if not semaphore.acquire(blocking=False):
                self._send_json(
                    503,
                    {"error": "Inference server busy; retry shortly"},
                    extra_headers={"Retry-After": "2"},
                )
                return
            try:
                self._proxy_upstream(payload, stream=stream)
            except urllib.error.HTTPError as exc:
                exc.close()
                self._send_json(502, {"error": f"Upstream HTTP {exc.code}"})
            except Exception:
                self._send_json(502, {"error": "Upstream inference error"})
            finally:
                semaphore.release()

    return _Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ai-hub OpenAI-compatible local inference server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--model", default=os.environ.get("AI_HUB_SERVE_MODEL", "ai-hub-local"))
    p.add_argument("--upstream-url", default=os.environ.get("AI_HUB_UPSTREAM_URL", ""))
    p.add_argument("--api-token", default=os.environ.get("AI_HUB_SERVE_TOKEN", ""))
    p.add_argument("--max-concurrent", type=int, default=int(os.environ.get("AI_HUB_SERVE_MAX_CONCURRENT", "4")))
    args = p.parse_args(argv)

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.model, args.upstream_url, args.api_token, max_concurrent=args.max_concurrent),
    )
    print(
        f"[ai-hub serve] listening on http://{args.host}:{args.port} (model={args.model}, max_concurrent={args.max_concurrent})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
