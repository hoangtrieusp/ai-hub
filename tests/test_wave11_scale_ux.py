# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Regression & unit tests for Wave 11 (Scale, Speed, Stability, Gmail-Only, Dashboard & CLI UX)."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_worker_gmail_only_cors_resume_deep_healthz_batch_and_ttl():
    worker_ts = (ROOT / "cloudflare" / "worker.ts").read_text(encoding="utf-8")
    for forbidden in ("DISCORD_WEBHOOK_URL", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "sendChatWebhookAlert"):
        assert forbidden not in worker_ts
    assert "ALERT_WEBHOOK_URL" in worker_ts
    assert "shouldSendAlertWithCooldown" in worker_ts
    assert 'request.method === "OPTIONS"' in worker_ts
    assert "buildCorsHeaders" in worker_ts
    assert 'action === "resume"' in worker_ts
    assert 'path === "/jobs/active-ids"' in worker_ts
    assert "d1_latency_ms" in worker_ts
    assert "computeWeakEtag" in worker_ts
    assert "If-None-Match" in worker_ts
    assert "next_cursor" in worker_ts
    assert "env.DB.batch([" in worker_ts
    assert "DELETE FROM job_events WHERE event_id IN" in worker_ts



def test_d1_migration_0003_alert_dedup_idempotent():
    schema_sql = (ROOT / "cloudflare" / "schema.sql").read_text(encoding="utf-8")
    mig_0003 = (ROOT / "cloudflare" / "migrations" / "0003_alert_dedup_and_indexes.sql").read_text(encoding="utf-8")

    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    conn.executescript(mig_0003)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "alert_dedup" in tables
    indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_alert_dedup_last_sent" in indexes
    conn.close()


def test_dashboard_xss_safe_and_ux_features():
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html
    assert "onclick=" not in html
    assert "Content-Security-Policy" in html
    assert "AbortController" in html
    assert "visibilitychange" in html
    assert "submitModal" in html
    assert "detailDrawer" in html
    assert "confirmModal" in html
    assert "toasts" in html
    assert "data-theme" in html


def test_serve_sse_streaming_and_backpressure_503():
    from engines.serve import make_handler

    gate = threading.Event()
    in_upstream = threading.Event()

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"delta":"hi"}\n\n')
                self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            in_upstream.set()
            gate.wait(timeout=3.0)
            raw = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    proxy = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler("demo", f"http://127.0.0.1:{up_port}", "tok", max_concurrent=1),
    )
    px_port = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        req_stream = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
            method="POST",
        )
        with urllib.request.urlopen(req_stream, timeout=5) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            text = resp.read().decode("utf-8")
            assert "data: [DONE]" in text

        def _slow_call():
            req = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "slow"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                r.read()

        t = threading.Thread(target=_slow_call, daemon=True)
        t.start()
        assert in_upstream.wait(timeout=3.0)

        req_burst = urllib.request.Request(
            f"http://127.0.0.1:{px_port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "burst"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer tok"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req_burst, timeout=5)
        assert exc.value.code == 503
        assert exc.value.headers.get("Retry-After") == "2"
        gate.set()
        t.join(timeout=3.0)
    finally:
        gate.set()
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_cli_doctor_watch_table_and_hints(capsys):
    import cli

    assert "Hint:" in cli.format_http_error(401, "Unauthorized")
    tbl = cli.fmt_table(["A", "B"], [["x", 1]])
    assert "A" in tbl and "x" in tbl

    class _MockHub(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path.startswith("/healthz"):
                payload = {"ok": True, "status": "healthy", "d1_ok": True, "d1_latency_ms": 2}
            elif self.path == "/jobs/job-done":
                payload = {"job_id": "job-done", "status": "completed", "current_step": 10, "max_steps": 10}
            elif self.path == "/jobs/active-ids":
                payload = {"ok": True, "active_job_ids": ["job-live-1"], "truncated": False}
            else:
                payload = {"counts": {"queued": 0, "running": 1, "completed": 2, "failed": 0}, "quotas": []}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHub)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    try:
        assert cli.main(["--hub-url", url, "--admin-token", "t", "healthz", "--deep", "--json"]) == 0
        hz_out = json.loads(capsys.readouterr().out)
        assert hz_out["d1_ok"] is True

        assert cli.main(["--hub-url", url, "--admin-token", "t", "doctor", "--json"]) == 0
        doc_out = json.loads(capsys.readouterr().out)
        assert doc_out["ok"] is True

        assert cli.main(["--hub-url", url, "--admin-token", "t", "watch", "job-done", "--interval", "1", "--max-polls", "2"]) == 0
        w_out = capsys.readouterr().out
        assert "job-done" in w_out and "completed" in w_out

        from scripts.gc_artifacts import fetch_active_job_ids, find_orphaned_paths

        ids, trunc = fetch_active_job_ids(url, "t")
        assert ids == {"job-live-1"} and trunc is False
        assert find_orphaned_paths(["ckpts/../etc/passwd", "ckpts/dead/a.bin"], ids) == ["ckpts/dead/a.bin"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_ddp_nccl_env_and_colab_signal_handlers():
    from kaggle_t4.launch_ddp import build_ddp_env
    import colab_worker

    env2 = build_ddp_env({}, gpu_count=2)
    assert env2["NCCL_P2P_DISABLE"] == "1"
    assert env2["NCCL_IB_DISABLE"] == "1"
    assert env2["TORCH_NCCL_ASYNC_ERROR_HANDLING"] == "1"
    env_custom = build_ddp_env({"NCCL_P2P_DISABLE": "0"}, gpu_count=2)
    assert env_custom["NCCL_P2P_DISABLE"] == "0"
    env1 = build_ddp_env({}, gpu_count=1)
    assert "NCCL_P2P_DISABLE" not in env1

    colab_worker.install_signal_handlers()
    assert callable(colab_worker.enable_hf_acceleration)
