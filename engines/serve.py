# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Lightweight OpenAI-compatible local inference server / proxy for ai-hub.

Exposes:
- GET     /healthz
- OPTIONS /v1/*
- GET     /v1/models
- POST    /v1/chat/completions  (supports both JSON and SSE stream: true)

Features:
- Fail-closed Bearer authentication (refuses unauthenticated non-loopback start)
- OpenAI SDK-compliant JSON error payloads and mid-stream SSE error events
- Strict model pinning (prevents arbitrary upstream model selection)
- Bounded concurrency semaphore (returns 503 Retry-After: 2 under saturation)
- Persistent HTTP keep-alive session to upstream with redirect blocking & 16 MiB cap
- Socket read timeouts and 1 MiB request body size cap
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_MAX_BODY_BYTES = 1_048_576  # 1 MiB
_MAX_UPSTREAM_BYTES = 16 * 1_048_576  # 16 MiB
_SOCKET_READ_TIMEOUT_SEC = 30.0
_UPSTREAM_CONNECT_TIMEOUT_SEC = 5.0
_UPSTREAM_READ_TIMEOUT_SEC = 120.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"Upstream redirect blocked ({code})", headers, fp)


def _is_valid_upstream_url(url: str) -> bool:
    if not url:
        return True
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname) and not parsed.username and not parsed.password


def _openai_error(message: str, err_type: str = "invalid_request_error", code: str | None = None) -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type, "code": code}}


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
    allowed_origins: str = "",
) -> type[BaseHTTPRequestHandler]:
    if upstream_url and not _is_valid_upstream_url(upstream_url):
        raise ValueError("Invalid upstream_url: must be http(s):// with no embedded credentials")
    limit = max(1, int(max_concurrent))
    semaphore = threading.BoundedSemaphore(limit)
    session_local = threading.local()
    origins_set = {o.strip() for o in allowed_origins.split(",") if o.strip()}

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

        def _cors_headers(self) -> dict[str, str]:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin or origin == "null" or not origins_set:
                return {}
            if "*" in origins_set:
                allow = "*"
            elif origin in origins_set:
                allow = origin
            else:
                return {}
            return {
                "Access-Control-Allow-Origin": allow,
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
                "Access-Control-Max-Age": "600",
                "Vary": "Origin",
            }

        def _send_json(self, status: int, body: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send_json(
                    200,
                    {"ok": True, "model": model_name, "upstream": bool(upstream_url), "max_concurrent": limit},
                )
                return
            if not _check_bearer(self.headers.get("Authorization", ""), api_token):
                self._send_json(401, _openai_error("Unauthorized", "authentication_error", "invalid_api_key"))
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "ai-hub"}]},
                )
                return
            self._send_json(404, _openai_error("Not Found", "invalid_request_error", "not_found"))

        def _send_sse_headers(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.end_headers()

        def _proxy_upstream(self, payload: dict[str, Any], stream: bool) -> bool:
            """Proxy to upstream; returns True if HTTP response headers were already sent."""
            target = f"{upstream_url.rstrip('/')}/v1/chat/completions"
            sess = _get_session()
            headers_sent = False
            if sess is not None:
                resp = sess.post(
                    target,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=(_UPSTREAM_CONNECT_TIMEOUT_SEC, _UPSTREAM_READ_TIMEOUT_SEC),
                    stream=True,
                    allow_redirects=False,
                )
                try:
                    if 300 <= resp.status_code < 400:
                        self._send_json(502, _openai_error(f"Upstream redirect blocked (HTTP {resp.status_code})", "server_error", "upstream_redirect"))
                        return True
                    if resp.status_code >= 400:
                        self._send_json(502, _openai_error(f"Upstream HTTP {resp.status_code}", "server_error", "upstream_error"))
                        return True
                    if stream:
                        self._send_sse_headers()
                        headers_sent = True
                        for chunk in resp.iter_content(chunk_size=None):
                            if not chunk:
                                continue
                            try:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                break
                        return True
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > _MAX_UPSTREAM_BYTES:
                            self._send_json(502, _openai_error("Upstream response exceeded size limit", "server_error", "upstream_too_large"))
                            return True
                        chunks.append(chunk)
                    data = json.loads(b"".join(chunks).decode("utf-8"))
                    self._send_json(200, data)
                    return True
                finally:
                    resp.close()

            req = urllib.request.Request(
                target,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            opener = urllib.request.build_opener(_NoRedirectHandler())
            with opener.open(req, timeout=_UPSTREAM_READ_TIMEOUT_SEC) as resp:
                if stream:
                    self._send_sse_headers()
                    headers_sent = True
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            break
                    return True
                raw_resp = resp.read(_MAX_UPSTREAM_BYTES + 1)
                if len(raw_resp) > _MAX_UPSTREAM_BYTES:
                    self._send_json(502, _openai_error("Upstream response exceeded size limit", "server_error", "upstream_too_large"))
                    return True
                data = json.loads(raw_resp.decode("utf-8"))
            self._send_json(200, data)
            return headers_sent or True

        def do_POST(self) -> None:
            if not _check_bearer(self.headers.get("Authorization", ""), api_token):
                self._send_json(401, _openai_error("Unauthorized", "authentication_error", "invalid_api_key"))
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, _openai_error("Not Found", "invalid_request_error", "not_found"))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, _openai_error("Invalid Content-Length"))
                return
            if length <= 0 or length > _MAX_BODY_BYTES:
                self._send_json(413, _openai_error(f"Payload must be 1..{_MAX_BODY_BYTES} bytes"))
                return

            try:
                self.connection.settimeout(_SOCKET_READ_TIMEOUT_SEC)
                raw = self.rfile.read(length)
            except TimeoutError:
                self._send_json(408, _openai_error("Request body read timed out", "timeout_error"))
                return

            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, _openai_error("Invalid JSON body"))
                return
            if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
                self._send_json(400, _openai_error("messages list is required"))
                return
            # Pin model to configured server model so callers cannot invoke arbitrary upstream models
            payload["model"] = model_name
            stream = bool(payload.get("stream", False))

            if not upstream_url:
                self._send_json(
                    503,
                    _openai_error(
                        "No --upstream-url configured (start Ollama/llama-server/vLLM and pass --upstream-url)",
                        "server_error",
                        "upstream_not_configured",
                    ),
                )
                return

            if not semaphore.acquire(blocking=False):
                self._send_json(
                    503,
                    _openai_error("Inference server busy; retry shortly", "rate_limit_error", "server_busy"),
                    extra_headers={"Retry-After": "2"},
                )
                return
            headers_sent = False
            try:
                headers_sent = self._proxy_upstream(payload, stream=stream)
            except urllib.error.HTTPError as exc:
                exc.close()
                if not headers_sent:
                    self._send_json(502, _openai_error(f"Upstream HTTP {exc.code}", "server_error", "upstream_error"))
            except Exception:
                if headers_sent and stream:
                    try:
                        err_ev = json.dumps(_openai_error("Upstream stream interrupted", "server_error", "stream_error"))
                        self.wfile.write(f"data: {err_ev}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except Exception:
                        pass
                elif not headers_sent:
                    self._send_json(502, _openai_error("Upstream inference error", "server_error", "upstream_error"))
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
    p.add_argument("--allowed-origins", default=os.environ.get("AI_HUB_SERVE_ALLOWED_ORIGINS", ""))
    p.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Explicitly allow unauthenticated mode (loopback hosts only)",
    )
    args = p.parse_args(argv)

    if not args.api_token:
        if not args.allow_unauthenticated or args.host not in _LOOPBACK_HOSTS:
            raise SystemExit(
                "[ai-hub serve] ERROR: --api-token (or AI_HUB_SERVE_TOKEN) is required. "
                "For local-only testing without auth, bind to 127.0.0.1/localhost and pass --allow-unauthenticated."
            )
    if args.upstream_url and not _is_valid_upstream_url(args.upstream_url):
        raise SystemExit("[ai-hub serve] ERROR: --upstream-url must be a valid http(s):// URL without credentials.")

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.model,
            args.upstream_url,
            args.api_token,
            max_concurrent=args.max_concurrent,
            allowed_origins=args.allowed_origins,
        ),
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
