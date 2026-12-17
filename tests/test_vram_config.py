# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import worker_wrapper as ww


def test_parse_min_vram_gb_defaults_and_valid(monkeypatch):
    monkeypatch.delenv("LOCAL_MIN_VRAM_GB", raising=False)
    assert ww._parse_min_vram_gb(5.5) == 5.5
    monkeypatch.setenv("LOCAL_MIN_VRAM_GB", "")
    assert ww._parse_min_vram_gb(5.5) == 5.5
    monkeypatch.setenv("LOCAL_MIN_VRAM_GB", "3.25")
    assert ww._parse_min_vram_gb(5.5) == 3.25
    monkeypatch.setenv("LOCAL_MIN_VRAM_GB", "0")
    assert ww._parse_min_vram_gb(5.5) == 0.0


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "-inf", "-1.5"])
def test_parse_min_vram_gb_rejects_invalid(monkeypatch, bad):
    monkeypatch.setenv("LOCAL_MIN_VRAM_GB", bad)
    with pytest.raises(ValueError):
        ww._parse_min_vram_gb(5.5)


def test_parse_wall_seconds(monkeypatch):
    monkeypatch.delenv("MAX_WALL_SECONDS", raising=False)
    assert ww.parse_wall_seconds(34200) == 34200
    monkeypatch.setenv("MAX_WALL_SECONDS", "7200")
    assert ww.parse_wall_seconds(34200) == 7200
    for bad in ("0", "-10", "abc"):
        monkeypatch.setenv("MAX_WALL_SECONDS", bad)
        with pytest.raises(ValueError):
            ww.parse_wall_seconds(34200)


def test_should_abort_zero_step():
    assert ww._should_abort_zero_step(0, 301.0, 300.0) is True
    assert ww._should_abort_zero_step(0, 120.0, 300.0) is False
    assert ww._should_abort_zero_step(1, 500.0, 300.0) is False
    assert ww._should_abort_zero_step(0, 999.0, 0.0) is False
