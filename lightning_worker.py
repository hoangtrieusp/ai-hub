# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

"""Lightning.ai Studio Worker (T4/L4 — 4h auto-sleep, 22h/mo)."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from worker_wrapper import parse_wall_seconds, validate_worker_env
from engines.train_unsloth import run_qlora_worker

_ENV_KEYS_TO_STRIP = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")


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
    for key in _ENV_KEYS_TO_STRIP:
        val = os.environ.get(key)
        if val is not None:
            os.environ[key] = val.strip()
    os.environ.setdefault("ZERO_STEP_TIMEOUT_SEC", "600")
    _log_gpu_status()
    validate_worker_env()
    # P1-36: Clamp wall clock below Lightning Studio's 4h (14400s) auto-sleep limit.
    run_qlora_worker(backend="lightning_t4", max_wall_seconds=min(parse_wall_seconds(13500), 13800))


if __name__ == "__main__":
    main()
