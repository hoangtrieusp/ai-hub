# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

"""MoLab / Google Colab Worker (12h session)."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from worker_wrapper import parse_wall_seconds, validate_worker_env
from engines.train_unsloth import run_qlora_worker


def _resolve_backend() -> str:
    raw = (
        os.environ.get("AI_HUB_BACKEND")
        or os.environ.get("MOLAB_BACKEND_NAME")
        or "molab_96g"
    ).strip()
    return raw or "molab_96g"


def _ensure_env(name: str, secret: bool = True) -> None:
    existing = (os.environ.get(name) or "").strip()
    if existing:
        os.environ[name] = existing
        return
    # P1-37: Prefer Google Colab userdata secrets when available.
    try:
        from google.colab import userdata  # type: ignore[import-not-found]
        colab_val = (userdata.get(name) or "").strip()
        if colab_val:
            os.environ[name] = colab_val
            return
    except Exception:
        pass
    is_interactive = sys.stdin.isatty() or ("ipykernel" in sys.modules)
    if not is_interactive:
        raise RuntimeError(f"Missing required environment variable in non-interactive mode: {name}")
    try:
        val = (getpass.getpass(f"Enter {name}: ") if secret else input(f"Enter {name}: ")).strip()
    except (EOFError, OSError) as exc:
        raise RuntimeError(f"Could not read required environment variable interactively: {name}") from exc
    if not val:
        raise RuntimeError(f"Required environment variable cannot be empty: {name}")
    os.environ[name] = val


def _log_gpu_status() -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if not torch.cuda.is_available():
        if os.environ.get("AI_HUB_ALLOW_CPU") == "1":
            print("[MOLAB] WARNING: torch is installed but CUDA is not available; AI_HUB_ALLOW_CPU=1 set.", flush=True)
            return
        raise RuntimeError("torch is installed but CUDA is not available (set AI_HUB_ALLOW_CPU=1 to override).")
    try:
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[MOLAB] CUDA GPU ready: {name} ({vram_gb:.1f} GB VRAM)", flush=True)
    except Exception:
        print("[MOLAB] CUDA GPU available.", flush=True)


def main() -> None:
    os.environ.setdefault("ZERO_STEP_TIMEOUT_SEC", "600")
    _ensure_env("AI_HUB_URL", secret=False)
    _ensure_env("AI_HUB_WORKER_TOKEN", secret=True)
    _ensure_env("HF_TOKEN", secret=True)
    _ensure_env("HF_CKPT_REPO", secret=False)
    validate_worker_env()
    _log_gpu_status()
    backend = _resolve_backend()
    # P2-23: Clamp wall clock below MoLab/Colab 12h (43200s) session limit.
    run_qlora_worker(backend=backend, max_wall_seconds=min(parse_wall_seconds(41400), 42600))


if __name__ == "__main__":
    main()
