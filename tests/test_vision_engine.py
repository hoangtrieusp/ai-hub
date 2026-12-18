# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import patch

import dispatch
from engines.vision_worker import _extract_metric


def test_extract_metric_nested(tmp_path: Path) -> None:
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps({"dev": {"mean_dice_agg": 0.7285}}), encoding="utf-8")
    assert _extract_metric(rep, "dev.mean_dice_agg") == 0.7285
    assert _extract_metric(rep, "dev.missing") is None
    assert _extract_metric(tmp_path / "nope.json", "dev.mean_dice_agg") is None


def test_trigger_modal_routes_vision_engine() -> None:
    dispatch._LAST_TRIGGER_TS.clear()
    with patch("dispatch.subprocess.run") as mock_run:
        ok = dispatch.trigger_modal("modal_a100", engine="vision")
        assert ok is True
        cmd = mock_run.call_args[0][0]
        assert Path(cmd[0]).stem.lower() == "modal"
        assert cmd[1:] == ["run", "--detach", "modal_vision.py::run_a100"]

    dispatch._LAST_TRIGGER_TS.clear()
    with patch("dispatch.subprocess.run") as mock_run:
        ok = dispatch.trigger_modal("modal_l4", engine="llm")
        assert ok is True
        cmd = mock_run.call_args[0][0]
        assert Path(cmd[0]).stem.lower() == "modal"
        assert cmd[1:] == ["run", "--detach", "modal_worker.py::run_l4"]
