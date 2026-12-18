# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_dispatch_pid_alive_permission_error():
    import dispatch

    assert dispatch._pid_alive(0) is False
    assert dispatch._pid_alive(-5) is False

    with mock.patch.object(os, "name", "posix"):
        with mock.patch.object(os, "kill", side_effect=PermissionError("Operation not permitted")):
            assert dispatch._pid_alive(12345) is True
        with mock.patch.object(os, "kill", side_effect=ProcessLookupError("No such process")):
            assert dispatch._pid_alive(12345) is False


def test_auto_research_bounded_job_id_contract():
    from engines.auto_research import _bounded_job_id

    prefix = "a" * 50 + "---" + "b" * 30
    suffix = "-run1"
    job_id = _bounded_job_id(prefix, suffix, max_len=64)
    assert len(job_id) <= 64
    assert job_id.endswith(suffix)
    assert not job_id[: -len(suffix)].endswith("-")

    hyphen_boundary = "x" * 58 + "-"
    bounded = _bounded_job_id(hyphen_boundary, suffix, max_len=64)
    assert len(bounded) <= 64
    assert bounded.endswith(suffix)
    assert not bounded[: -len(suffix)].endswith("-")


def test_data_factory_verify_code_rejects_bad_syntax():
    from engines.data_factory import verify_code

    assert verify_code("def foo(:\n    pass", "def test_ok(): assert True") is False
    assert verify_code("def foo(): return 1", "def test_bad(:\n    assert True") is False


def test_merge_soar_trim_and_orthogonalize_rejects_empty_and_nan():
    torch = pytest.importorskip("torch")
    from plugins.merge_soar import _trim_and_orthogonalize

    with pytest.raises(ValueError, match="empty"):
        _trim_and_orthogonalize([], [], 0.5)

    nan_tensor = torch.tensor([1.0, float("nan")])
    with pytest.raises(ValueError, match="Non-finite"):
        _trim_and_orthogonalize([nan_tensor], [1.0], 0.5)


@pytest.mark.parametrize("bad_k", ["0", "-1"])
def test_ttc_router_cli_rejects_non_positive_k(bad_k: str):
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "plugins" / "ttc_router.py"), "--k", bad_k],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    assert res.returncode != 0
    assert "--k" in (res.stderr + res.stdout)


def test_healthcheck_syntax():
    hc_path = REPO_ROOT / "healthcheck.py"
    source = hc_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(hc_path))
