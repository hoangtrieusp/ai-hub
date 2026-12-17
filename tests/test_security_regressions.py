# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import zipfile
from pathlib import Path
import pytest

import dispatch
from engines import data_factory, vision_worker
import submit_vision
from plugins import ttc_router

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_clean_subprocess_env_strips_admin_token(monkeypatch):
    monkeypatch.setenv("AI_HUB_ADMIN_TOKEN", "super-secret-admin")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "worker-tok")
    env = dispatch.clean_subprocess_env()
    assert "AI_HUB_ADMIN_TOKEN" not in env
    assert env["AI_HUB_WORKER_TOKEN"] == "worker-tok"


def test_verify_code_blocks_sandbox_escapes():
    escapes = [
        ("__import__('os').listdir('.')", "assert True"),
        ("import importlib\nimportlib.import_module('os')", "assert True"),
        ("import subprocess\nsubprocess.check_output(['id'])", "assert True"),
        ("x = '{0.__class__.__mro__}'.format(())", "assert True"),
        ("import pytest\npytest.main(['-q'])", "assert True"),
    ]
    for sol, tst in escapes:
        assert data_factory.verify_code(sol, tst) is False


def test_safe_extract_zip_blocks_zip_slip(tmp_path):
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe path"):
        vision_worker._safe_extract_zip(bad_zip, tmp_path / "out")


def test_zip_dir_excludes_secrets_and_git(tmp_path):
    src = tmp_path / "bundle"
    src.mkdir()
    (src / "train.py").write_text("print('ok')", encoding="utf-8")
    (src / ".env").write_text("SECRET=1", encoding="utf-8")
    (src / ".env.local").write_text("SECRET=2", encoding="utf-8")
    (src / ".git").mkdir()
    (src / ".git" / "config").write_text("gitcfg", encoding="utf-8")
    out_zip = tmp_path / "out.zip"
    submit_vision._zip_dir(src, out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
    assert names == ["train.py"]


def test_extract_metric_handles_malformed_and_bool(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert vision_worker._extract_metric(bad, "val") is None
    bool_json = tmp_path / "bool.json"
    bool_json.write_text('{"ok": true, "nan_str": "nan"}', encoding="utf-8")
    assert vision_worker._extract_metric(bool_json, "ok") is None
    assert vision_worker._extract_metric(bool_json, "nan_str") is None


def test_clip_draft_small_limits():
    assert ttc_router._clip_draft("abcdefghij", 0) == ""
    assert len(ttc_router._clip_draft("abcdefghij", 8)) <= 8


def test_worker_ts_security_invariants():
    ts = (REPO_ROOT / "cloudflare" / "worker.ts").read_text(encoding="utf-8")
    assert "constantTimeEqual" in ts
    assert "X-Content-Type-Options" in ts
    assert "Cache-Control" in ts
    assert "MAX_BODY_BYTES" in ts
