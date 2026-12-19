# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Wave 12 production hardening & chatbot compatibility regression suite."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parent.parent


def test_apps_script_bridge_no_isfatal_and_matches_worker_subject() -> None:
    src = (REPO / "apps_script_bridge.gs").read_text(encoding="utf-8")
    assert "isFatal" not in src, "Undeclared isFatal ReferenceError must be removed"
    assert 'dataSeverity === "FATAL"' in src
    assert "var rlCap = isCritical ? 10 : 20;" in src
    assert "return Boolean(isCritical);" in src
    # Verify regex matches worker.ts subject format "[AI-HUB-NOTIFY] [ai-hub] [FATAL] ZOMBIE FATAL job-1"
    pat = re.compile(r"^(?:\[AI-HUB(?:-NOTIFY)?\]\s*)+\[?(?:ZOMBIE\s+)?FATAL\]?\b", re.IGNORECASE)
    assert pat.search("[AI-HUB-NOTIFY] [ai-hub] [FATAL] Job failed")
    assert pat.search("[AI-HUB-NOTIFY] ZOMBIE FATAL job-1")
    assert not pat.search("[AI-HUB-NOTIFY] [ai-hub] [OK] Job completed")


def test_worker_ts_wave12_fixes() -> None:
    src = (REPO / "cloudflare" / "worker.ts").read_text(encoding="utf-8")
    # 1. /admin/quotas must NOT call readJsonObject a second time
    q_idx = src.index('if (request.method === "POST" && path === "/admin/quotas")')
    q_block = src[q_idx : q_idx + 400]
    assert "readJsonObject" not in q_block
    # 2. CORS must fail closed when ALLOWED_ORIGINS is empty
    assert "if (!allowedRaw) return {};" in src
    assert 'if (!origin || origin === "null") return {};' in src
    # 3. X-Request-Id header attached and exposed
    assert "X-Request-Id" in src
    # 4. Sargable zombie reap WHERE clause (no COALESCE(last_heartbeat_at, updated_at) in WHERE)
    assert "WHERE status = 'running' AND COALESCE(last_heartbeat_at, updated_at)" not in src
    # 5. Conditional DAG cascade in scheduled()
    assert 'if (zombieResults.some((z) => z.status === "failed"))' in src
    # 6. Single-job zombie alert includes job_id
    assert "fatalZombies.length === 1 ? { job_id: fatalZombies[0].job_id }" in src
    # 7. HTTPS URL validator for webhook & dashboard
    assert "function isValidHttpsUrl(" in src
    # 8. Engine normalization llm -> qlora
    assert "function normalizeEngineTag(" in src


def test_d1_migration_0004_and_schema_partial_index() -> None:
    mig = (REPO / "cloudflare" / "migrations" / "0004_scale_indexes_and_cleanup.sql").read_text(encoding="utf-8")
    schema = (REPO / "cloudflare" / "schema.sql").read_text(encoding="utf-8")
    assert "idx_jobs_stale_workers" in mig
    assert "WHERE worker_instance_id IS NOT NULL" in mig
    assert "idx_jobs_stale_workers" in schema


def test_dashboard_unwraps_job_and_validates_url() -> None:
    html = (REPO / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "jobRes.data.job" in html
    assert "function isAllowedHubUrl(" in html
    for bad in (" ? check Admin Token", " ? backend=", " ? D1 ", " ? JSON "):
        assert bad not in html
    assert "\u00b7" in html
    assert "state.blocked = stRes.data.blocked_jobs" in html


def test_cli_url_validation_and_secret_redaction_and_watch_unwrap() -> None:
    import cli

    assert cli.is_valid_hub_url("https://example.workers.dev")
    assert cli.is_valid_hub_url("http://127.0.0.1:8787")
    assert cli.is_valid_hub_url("http://localhost:8787")
    assert not cli.is_valid_hub_url("http://localhost.evil.com")
    assert not cli.is_valid_hub_url("http://127.0.0.1.evil.com")
    assert not cli.is_valid_hub_url("https://user:pass@example.workers.dev")
    assert not cli.is_valid_hub_url("http://example.com")

    redacted = cli.redact_secrets("github_pat_1234567890abcdef gsk_1234567890abcdef api_key=supersecret https://u:p@host.com/x")
    assert "1234567890" not in redacted
    assert "supersecret" not in redacted
    assert "u:p@" not in redacted

    # Verify _cmd_watch unwraps {"job": {...}}
    class _Args:
        hub_url = "https://example.workers.dev"
        admin_token = "tok"
        job_id = "job-1"
        interval = 1.0
        max_polls = 1
        json = True

    with patch.object(cli, "hub_request", return_value={"job": {"job_id": "job-1", "status": "completed", "current_step": 10, "max_steps": 10}}):
        rc = cli._cmd_watch(_Args())
        assert rc == 0


def test_gc_artifacts_refuses_apply_on_status_fallback() -> None:
    from scripts import gc_artifacts

    def _fake_hub(url: str, path: str, **kwargs):
        if path == "/jobs/active-ids":
            raise RuntimeError("404 not found")
        return {"recent_jobs": [{"job_id": "j1", "status": "running"}], "truncated": False}

    with patch.object(gc_artifacts, "hub_request", side_effect=_fake_hub):
        active, truncated = gc_artifacts.fetch_active_job_ids("https://example.workers.dev", "tok")
        assert "j1" in active
        assert truncated is True


def test_export_modelfile_rejects_control_chars_and_escapes_backslashes() -> None:
    from engines.export import generate_ollama_modelfile

    with pytest.raises(ValueError):
        generate_ollama_modelfile("/tmp/model.gguf\nSYSTEM evil")
    mf = generate_ollama_modelfile("/tmp/model.gguf", system_prompt='a\\b """c"""')
    assert "FROM /tmp/model.gguf" in mf
    assert '\\\\' in mf
    assert '\\"\\"\\"' in mf


def test_train_unsloth_and_colab_worker_wiring() -> None:
    unsloth_src = (REPO / "engines" / "train_unsloth.py").read_text(encoding="utf-8")
    assert '"engine": "qlora"' in unsloth_src
    colab_src = (REPO / "colab_worker.py").read_text(encoding="utf-8")
    assert "run_qlora_worker(backend=backend, max_wall_seconds=max_wall_sec)" in colab_src
    ww_src = (REPO / "worker_wrapper.py").read_text(encoding="utf-8")
    assert 'os.environ.get("AI_HUB_PREEMPT_REQUESTED") == "1"' in ww_src


def test_serve_py_auth_required_and_openai_errors_and_model_pinning() -> None:
    from engines import serve

    # Refuse unauthenticated start on non-loopback or without --allow-unauthenticated
    with pytest.raises(SystemExit):
        serve.main(["--host", "0.0.0.0", "--port", "0", "--api-token", ""])
    with pytest.raises(SystemExit):
        serve.main(["--host", "127.0.0.1", "--port", "0", "--api-token", ""])
    with pytest.raises(SystemExit):
        serve.main(["--host", "0.0.0.0", "--port", "0", "--api-token", "", "--allow-unauthenticated"])

    # Spin up mock upstream to verify model pinning + OpenAI error JSON + CORS
    seen_models: list[str] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_models.append(body.get("model", ""))
            out = json.dumps({"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "hi"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    up_port = up_srv.server_address[1]
    t_up = threading.Thread(target=up_srv.serve_forever, daemon=True)
    t_up.start()

    proxy_srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        serve.make_handler(
            "pinned-model",
            upstream_url=f"http://127.0.0.1:{up_port}",
            api_token="secret-tok",
            allowed_origins="https://chat.example.com",
        ),
    )
    p_port = proxy_srv.server_address[1]
    t_p = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    t_p.start()

    try:
        # 1. 401 returns OpenAI error object shape
        req401 = urllib.request.Request(f"http://127.0.0.1:{p_port}/v1/models")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req401, timeout=5)
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert exc_info.value.code == 401
        assert isinstance(err_body["error"], dict)
        assert err_body["error"]["type"] == "authentication_error"

        # 2. OPTIONS preflight honors allowed_origins and rejects unlisted origins
        opt_ok = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            method="OPTIONS",
            headers={"Origin": "https://chat.example.com"},
        )
        with urllib.request.urlopen(opt_ok, timeout=5) as r:
            assert r.status == 204
            assert r.headers.get("Access-Control-Allow-Origin") == "https://chat.example.com"

        opt_bad = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            method="OPTIONS",
            headers={"Origin": "https://evil.example.com"},
        )
        with urllib.request.urlopen(opt_bad, timeout=5) as r:
            assert r.headers.get("Access-Control-Allow-Origin") is None

        # 3. Model pinning overrides caller-supplied model
        chat_req = urllib.request.Request(
            f"http://127.0.0.1:{p_port}/v1/chat/completions",
            data=json.dumps({"model": "evil-other-model", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
            headers={"Authorization": "Bearer secret-tok", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(chat_req, timeout=5) as r:
            assert r.status == 200
        assert seen_models == ["pinned-model"]
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        up_srv.shutdown()
        up_srv.server_close()
