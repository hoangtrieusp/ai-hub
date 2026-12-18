# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Wave 6 (Round 1 + Round 2) security, cost, and stability fixes."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest


def test_wave6_schema_and_worker_ts_invariants() -> None:
    schema = Path("cloudflare/schema.sql").read_text(encoding="utf-8")
    worker_ts = Path("cloudflare/worker.ts").read_text(encoding="utf-8")

    # P1-01: deleting_at column & cron check
    assert "deleting_at INTEGER" in schema
    assert "COALESCE(deleting_at, 0) < unixepoch() - 600" in worker_ts
    # P1-68: last_reported_sec & cumulative_elapsed_sec
    assert "last_reported_sec INTEGER NOT NULL DEFAULT 0" in schema
    assert "cumulative_elapsed_sec" in worker_ts
    # P1-55: ON DELETE RESTRICT on parent_job_id
    assert "ON DELETE RESTRICT" in schema
    # P0-01: engine filtering on /jobs/claim
    assert "json_extract(j.config_json, '$.engine')" in worker_ts
    # P0-16: MAX_PREEMPTS cap
    assert "MAX_PREEMPTS = 20" in worker_ts
    # P1-54: prune action in /command
    assert '"prune"' in worker_ts
    # P1-62: redirect: "manual" in sendGeminiAlert
    assert 'redirect: "manual"' in worker_ts
    # P1-89: secret redaction
    assert "function redactSecrets(" in worker_ts

    # Verify schema executes cleanly in SQLite
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema)
    finally:
        conn.close()


def test_wave6_workflows_security_and_kaggle_slugs() -> None:
    dispatcher = Path(".github/workflows/cloud_dispatcher.yml").read_text(encoding="utf-8")
    assert "KAGGLE_T4_SLUG" in dispatcher
    assert "KAGGLE_TPU_SLUG" in dispatcher

    factory = Path(".github/workflows/data_eval_factory.yml").read_text(encoding="utf-8")
    assert "/tmp/reported_sec" not in factory
    assert "mktemp -d" in factory
    assert "realpath -e --" in factory
    assert "_NoRedirect" in factory


def test_wave6_data_factory_blocks_typing_and_format_rce() -> None:
    from engines.data_factory import _is_safe_python_source, extract_boxed

    # P0-09 & P0-12: operator, string, typing, str.format, str.format_map, null bytes
    assert not _is_safe_python_source("import typing\ntyping.get_type_hints(lambda: None)")
    assert not _is_safe_python_source("import operator\noperator.attrgetter('__class__')(1)")
    assert not _is_safe_python_source("import string\nstring.Formatter().get_field('x', (), {})")
    assert not _is_safe_python_source("'{0.__class__}'.format(1)")
    assert not _is_safe_python_source("'{a.__class__}'.format_map({'a': 1})")
    assert not _is_safe_python_source("x = 1\x00")
    assert _is_safe_python_source("import math\ndef solve(x):\n    return math.sqrt(x)\n")

    # P1-30: truncated \boxed{ returns empty string, escaped brace handled
    assert extract_boxed(r"Step 1: \boxed{42") == ""
    assert extract_boxed(r"Answer: \boxed{42}") == "42"


def test_wave6_healthcheck_hf_prefix_and_required_keys() -> None:
    hc = Path("healthcheck.py").read_text(encoding="utf-8")
    assert 'f.startswith(f"ckpts/{job_id}/")' in hc
    assert '"AI_HUB_WORKER_TOKEN"' in hc
    assert "_NoRedirectHandler" in hc


def test_wave6_vision_worker_env_symlink_and_step_regex() -> None:
    from engines.vision_worker import (
        _parse_step_from_line,
        _reject_symlinks_in_dir,
        _sanitize_child_env,
    )

    # P0-08: HF_TOKEN stripped case-insensitively, watchdog/loader overrides blocked
    env = _sanitize_child_env(
        {"PATH": "/usr/bin", "hf_token": "hf_secret", "KEEP": "ok"},
        {"IDLE_OUTPUT_TIMEOUT_SEC": "0", "LD_AUDIT": "/evil.so", "PYTHONUSERBASE": "/tmp"},
    )
    assert "hf_token" not in env
    assert "HF_TOKEN" not in env
    assert "IDLE_OUTPUT_TIMEOUT_SEC" not in env
    assert "LD_AUDIT" not in env
    assert "PYTHONUSERBASE" not in env
    assert env["KEEP"] == "ok"

    # P1-20 & P1-87: ANSI strip, step priority over Epoch 0, linear time on long line
    assert _parse_step_from_line("\x1b[32mEpoch 0/10, Step 50/500\x1b[0m") == 50
    long_junk = "epoch " + ("x" * 20000)
    assert _parse_step_from_line(long_junk) is None

    # P0-15: symlink inside output_dir is rejected
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        target = root / "real.txt"
        target.write_text("ok", encoding="utf-8")
        out_dir = root / "out"
        out_dir.mkdir()
        link = out_dir / "leak.txt"
        os.symlink(target, link)
        with pytest.raises((ValueError, RuntimeError)):
            _reject_symlinks_in_dir(out_dir)


def test_wave6_dispatch_no_free_to_paid_when_busy_and_bool_gate() -> None:
    import dispatch

    # P2-05 / P2-53: NaN and bool rejected in eval gate
    assert dispatch._resolve_gate_eval_score({"eval_score": float("nan")}, {}) is None
    assert dispatch._resolve_gate_eval_score({"eval_score": True}, {}) is None
    assert dispatch._resolve_gate_eval_score({"eval_score": 0.75}, {}) == pytest.approx(0.75)

    # P1-70 / P1-78: vision blocked on kaggle_t4/local_4060, gh_actions only data_prep/eval
    src = Path("dispatch.py").read_text(encoding="utf-8")
    assert "SUPPORTED_STAGES_BY_BACKEND" in src
    assert "_NoRedirectHandler" in src


def test_wave6_worker_wrapper_redaction_and_feistel_seed() -> None:
    from worker_wrapper import FeistelDataCursor, PreemptRequestedError, redact_secrets

    # P1-89: redact Bearer, hf_, gsk_, query tokens
    redacted = redact_secrets("Auth Bearer secret123 hf_abcdefgh123456 gsk_abcd1234567890 token=secret_query_val")
    assert "secret123" not in redacted
    assert "hf_abcdefgh123456" not in redacted
    assert "gsk_abcd1234567890" not in redacted
    assert "token=secret_query_val" not in redacted

    # P1-71: PreemptRequestedError marker
    err = PreemptRequestedError("wall clock")
    assert getattr(err, "is_preempt", False) is True

    # P1-91: Feistel seed clamped consistently to 31-bit non-negative
    c1 = FeistelDataCursor(100, seed=-5)
    c2 = FeistelDataCursor(100, seed=(-5) & 0x7FFFFFFF)
    assert c1.seed == c2.seed
    assert c1.sample_index(0) == c2.sample_index(0)


def test_wave6_auto_research_trial_ranking_and_bounded_id() -> None:
    from engines.auto_research import _bounded_job_id, _trial_rank_key

    # P1-32: 3-seed trial with lower loss beats 2-seed trial with higher loss when evals=[]
    good_3 = [{"best_val_loss": 1.2}, {"best_val_loss": 1.25}, {"best_val_loss": 1.15}]
    bad_2 = [{"best_val_loss": 5.8}, {"best_val_loss": 5.9}]
    assert _trial_rank_key(good_3) < _trial_rank_key(bad_2)

    # P1-33: bounded job IDs stay <= 64 chars and share consistent prefix across seed lengths
    long_study = "s" * 70
    id7 = _bounded_job_id(long_study, "-t1-s7")
    id42 = _bounded_job_id(long_study, "-t1-s42")
    assert len(id7) <= 64 and len(id42) <= 64
    assert id7 != id42


def test_wave6_ttc_router_eval_exits_nonzero_on_all_errors(tmp_path: Path) -> None:
    import subprocess
    import sys

    bench = tmp_path / "bench.jsonl"
    bench.write_text('{"prompt": "2+2?", "gold": "4", "task": "math"}\n', encoding="utf-8")

    # P0-21: without valid API keys/servers, 100% errors must exit non-zero (never 0)
    env = {k: v for k, v in os.environ.items() if "API_KEY" not in k and "GROQ" not in k}
    env["GROQ_API_KEY"] = ""
    env["OPENROUTER_API_KEY"] = ""
    env["GOOGLE_API_KEY"] = ""
    env["LOCAL_LLM_URL"] = "http://127.0.0.1:1/v1"
    proc = subprocess.run(
        [sys.executable, "plugins/ttc_router.py", "--mode", "eval", "--dataset", str(bench), "--k", "1"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0


def test_wave6_apps_script_bridge_invariants() -> None:
    bridge = Path("apps_script_bridge.gs").read_text(encoding="utf-8")
    assert "followRedirects: false" in bridge
    assert "Utilities.getUuid()" in bridge
    assert "hasOwnProperty" in bridge

def test_verify_math_works_in_worker_thread() -> None:
    import importlib.util
    import threading
    from engines.data_factory import verify_math

    assert verify_math(r"Answer: \boxed{42}", "42")
    has_mv = importlib.util.find_spec("math_verify") is not None
    results: list[bool] = []

    def _run() -> None:
        if has_mv:
            results.append(verify_math(r"Result: \boxed{\frac{1}{2}}", "0.5"))
        else:
            results.append(verify_math(r"Result: \boxed{42}", "42"))
        results.append(verify_math(r"Result: \boxed{42}", "99"))

    t = threading.Thread(target=_run)
    t.start()
    t.join(timeout=10)
    assert results == [True, False]
