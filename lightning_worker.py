# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

"""Lightning.ai Studio Worker (T4/L4 — 4h auto-sleep, 22h/mo)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from worker_wrapper import parse_wall_seconds, validate_worker_env
from engines.train_unsloth import run_qlora_worker

_ENV_KEYS_TO_STRIP = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")
_STUDIO_TIMEOUT_SEC = 14400
_DEFAULT_WALL_MARGIN_SEC = 900


def _resolve_backend() -> str:
    raw = (os.environ.get("AI_HUB_BACKEND") or "lightning_t4").strip()
    return raw or "lightning_t4"


def _parse_wall_margin_sec(default: int = _DEFAULT_WALL_MARGIN_SEC) -> int:
    raw = (os.environ.get("AI_HUB_WALL_MARGIN_SEC") or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"AI_HUB_WALL_MARGIN_SEC must be an integer, got {raw!r}") from exc
    if val < 60 or val >= _STUDIO_TIMEOUT_SEC:
        raise ValueError(
            f"AI_HUB_WALL_MARGIN_SEC must be in [60, {_STUDIO_TIMEOUT_SEC - 1}], got {val}"
        )
    return val


def _log_gpu_status() -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if not torch.cuda.is_available():
        if os.environ.get("AI_HUB_ALLOW_CPU") == "1":
            print("[LIGHTNING] WARNING: torch is installed but CUDA is not available; AI_HUB_ALLOW_CPU=1 set.", flush=True)
            return
        raise RuntimeError("torch is installed but CUDA is not available (set AI_HUB_ALLOW_CPU=1 to override).")
    try:
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[LIGHTNING] CUDA GPU ready: {name} ({vram_gb:.1f} GB VRAM)", flush=True)
    except Exception:
        print("[LIGHTNING] CUDA GPU available.", flush=True)


def main() -> None:
    started_ts = time.monotonic()
    for key in _ENV_KEYS_TO_STRIP:
        val = os.environ.get(key)
        if val is not None:
            os.environ[key] = val.strip()
    os.environ.setdefault("ZERO_STEP_TIMEOUT_SEC", "600")
    # Fail fast on missing/invalid env vars before probing CUDA.
    validate_worker_env()
    _log_gpu_status()
    backend = _resolve_backend()
    # P1-36: Clamp wall clock below Lightning Studio's 4h (14400s) auto-sleep limit with configurable safety margin.
    wall_cap = max(60, _STUDIO_TIMEOUT_SEC - _parse_wall_margin_sec())
    max_wall = min(parse_wall_seconds(wall_cap), wall_cap)
    try:
        run_qlora_worker(backend=backend, max_wall_seconds=max_wall)
    finally:
        elapsed_sec = max(1, int(time.monotonic() - started_ts))
        print(f"[LIGHTNING] backend={backend} session_elapsed_sec={elapsed_sec}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()


if __name__ == "__main__":
    main()
