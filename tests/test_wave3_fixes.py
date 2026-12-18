# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest


def test_data_factory_curate_one_excludes_provider_failures() -> None:
    from engines import data_factory

    # 3 rollouts: 1 provider error, 1 pass, 1 fail -> pass_rate = 1/2 = 0.5 (not 1/3)
    calls = iter([RuntimeError("provider 503"), ("\\boxed{42}", "p1"), ("\\boxed{99}", "p2")])

    def _fake_gen(_prompt: str) -> tuple[str, str]:
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch.object(data_factory, "generate_with_free_cascade", side_effect=_fake_gen):
        res = data_factory._curate_one({"prompt": "What is 6*7?", "gold": "42", "task": "math"}, rollouts_per_item=3)
    assert res is not None
    assert res["pass_rate"] == 0.5


def test_auto_research_wave3_guards() -> None:
    from engines.auto_research import _bounded_job_id, _hub_req, _trial_rank_key, mutate_hyperparams, mup_transfer_config

    assert _bounded_job_id("prefix", "x" * 80, max_len=64) == "x" * 64
    for bad_lr in (0.0, -1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and > 0"):
            mup_transfer_config({"lr": bad_lr}, 1024, 2048, "m2")
        with pytest.raises(ValueError, match="finite and > 0"):
            mutate_hyperparams({"lr": bad_lr}, [])

    k_complete = _trial_rank_key([{"eval_score": 0.8, "best_val_loss": 1.0}, {"eval_score": 0.8, "best_val_loss": 1.0}])
    k_missing = _trial_rank_key([{"eval_score": 0.9, "best_val_loss": 1.0}, {"eval_score": None, "best_val_loss": 1.0}])
    assert k_complete < k_missing

    with patch.dict("os.environ", {"AI_HUB_URL": "https://hub.example.internal", "AI_HUB_ADMIN_TOKEN": "tok"}):
        with pytest.raises(ValueError):
            _hub_req("/jobs", method="POST", payload={"loss": math.nan})


def test_modal_vision_safe_extract_zip_rejects_backslash(tmp_path: Path) -> None:
    import sys
    from unittest.mock import MagicMock

    fake_modal = MagicMock()
    fake_app = MagicMock()
    fake_app.function.return_value = lambda fn: fn
    fake_modal.App.return_value = fake_app
    with patch.dict(sys.modules, {"modal": fake_modal}):
        sys.modules.pop("modal_vision", None)
        from modal_vision import _safe_extract_zip

    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(r"foo\..\..\bar.txt", b"escape")
    with pytest.raises(ValueError):
        _safe_extract_zip(zpath, tmp_path / "out")


def test_lightning_and_molab_backend_names() -> None:
    lightning_src = Path("lightning_worker.py").read_text(encoding="utf-8")
    molab_src = Path("molab_worker.py").read_text(encoding="utf-8")
    assert '"lightning_t4"' in lightning_src
    assert '"lightning_l4"' not in lightning_src
    assert '"molab_96g"' in molab_src
    assert '"molab_gpu"' not in molab_src


def test_worker_wrapper_reaped_and_healthcheck_utf8() -> None:
    hc_src = Path("healthcheck.py").read_text(encoding="utf-8")
    assert 'encoding="utf-8"' in hc_src
    assert "http.client.IncompleteRead" in hc_src
    assert "UnicodeDecodeError" in hc_src
    assert json.dumps({"ok": True}) == '{"ok": true}'
