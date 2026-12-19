# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave 10 platform additions (CLI, eval, GC, export, serve, workers, audit, ops)."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_eval_harness_metrics_and_champion_gate():
    from engines.eval_harness import (
        compare_candidate_vs_champion,
        compute_classification_metrics,
        compute_pass_at_k,
        compute_pass_pow_k,
        compute_timeseries_metrics,
        compute_wer_cer,
    )

    assert compute_pass_at_k(10, 0, 1) == 0.0
    assert compute_pass_at_k(10, 10, 5) == 1.0
    assert 0.0 < compute_pass_at_k(10, 2, 3) < 1.0
    assert compute_pass_pow_k(10, 5, 2) == pytest.approx(0.25)

    w0 = compute_wer_cer(["xin chao the gioi"], ["xin chao the gioi"])
    assert w0["wer"] == 0.0 and w0["cer"] == 0.0
    w1 = compute_wer_cer(["a b c d"], ["a b x d"])
    assert w1["wer"] == pytest.approx(0.25)
    assert w1["cer"] > 0.0

    cls_m = compute_classification_metrics(["a", "b", "a", "b"], ["a", "b", "a", "a"])
    assert cls_m["accuracy"] == pytest.approx(0.75)
    assert 0.7 < cls_m["macro_f1"] < 0.8

    ts_m = compute_timeseries_metrics([10.0, 20.0, 30.0], [10.0, 22.0, 28.0], insample_naive_scale=5.0)
    assert ts_m["mae"] == pytest.approx(4.0 / 3.0, rel=1e-4)
    assert ts_m["rmse"] > ts_m["mae"]
    assert ts_m["mase"] < 1.0

    gate = compare_candidate_vs_champion(0.85, 0.80, min_delta=0.01)
    assert gate["promote"] is True
    gate_low = compare_candidate_vs_champion(0.79, 0.80, min_delta=0.01)
    assert gate_low["promote"] is False


def test_gc_artifacts_identifies_orphans_and_preserves_referenced():
    from scripts.gc_artifacts import find_orphaned_paths

    repo_files = [
        "ckpts/job-active/adapter.safetensors",
        "ckpts/job-orphan/adapter.safetensors",
        "vision_bundles/job-old/model.pt",
        "README.md",
    ]
    orphans = find_orphaned_paths(
        repo_files,
        active_job_ids={"job-active"},
        cleanup_job_ids={"job-active", "job-orphan", "job-old"},
    )
    assert "ckpts/job-active/adapter.safetensors" not in orphans
    assert "README.md" not in orphans
    assert "ckpts/job-orphan/adapter.safetensors" in orphans
    assert "vision_bundles/job-old/model.pt" in orphans


def test_export_ollama_modelfile_and_sanitization(tmp_path: Path):
    from engines.export import generate_ollama_modelfile

    text = generate_ollama_modelfile(
        tmp_path / "model-q4_k_m.gguf",
        system_prompt="You are a concise assistant.",
        temperature=0.3,
        num_ctx=4096,
    )
    assert "FROM " in text
    assert "PARAMETER temperature 0.3" in text
    assert "PARAMETER num_ctx 4096" in text
    assert "You are a concise assistant." in text


def test_serve_openai_compatible_http_endpoints():
    from engines.serve import make_handler

    handler_cls = make_handler(
        model_name="demo-model",
        upstream_url="",
        api_token="test-secret-token",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # /healthz works without auth
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["model"] == "demo-model"

        # /v1/models rejects missing auth
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
        assert exc.value.code == 401

        # /v1/models succeeds with valid Bearer token
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer test-secret-token"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["object"] == "list"
            assert body["data"][0]["id"] == "demo-model"
    finally:
        server.shutdown()
        server.server_close()


def test_cli_parser_and_dry_run_command(capsys):
    import cli

    rc = cli.main(["dry-run", "--task-type", "sft_lora", "--backend", "kaggle_t4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sft_lora" in out


def test_colab_worker_and_ddp_launcher_importable():
    import colab_worker
    from kaggle_t4 import launch_ddp

    assert callable(colab_worker.main)
    assert callable(launch_ddp.build_launch_cmd)
    cmd = launch_ddp.build_launch_cmd("train.py", gpu_count=2)
    assert any("torchrun" in part or "distributed.run" in part for part in cmd)
    cmd_single = launch_ddp.build_launch_cmd("train.py", gpu_count=1)
    assert "train.py" in cmd_single


def test_d1_schema_and_migration_0002_apply_cleanly():
    schema_sql = (ROOT / "cloudflare" / "schema.sql").read_text(encoding="utf-8")
    mig_0002 = (ROOT / "cloudflare" / "migrations" / "0002_job_events_audit.sql").read_text(encoding="utf-8")

    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    conn.executescript(mig_0002)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "job_events" in tables
    indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "idx_job_events_job_time" in indexes
    assert "idx_job_events_recent" in indexes
    conn.close()


def test_worker_admin_quotas_events_dashboard_and_docker_security():
    worker_ts = (ROOT / "cloudflare" / "worker.ts").read_text(encoding="utf-8")
    assert 'path === "/admin/quotas"' in worker_ts
    assert 'path === "/events"' in worker_ts
    assert "recordJobEvent" in worker_ts
    assert "DISCORD_WEBHOOK_URL" not in worker_ts
    assert "TELEGRAM_BOT_TOKEN" not in worker_ts
    assert "ALERT_WEBHOOK_URL" in worker_ts

    dashboard_html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "sessionStorage" in dashboard_html
    assert "/status" in dashboard_html
    assert "/events" in dashboard_html

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER aihub" in dockerfile

    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "read_only: true" in compose
    assert "no-new-privileges:true" in compose
