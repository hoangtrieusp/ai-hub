# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Google Colab Worker (T4 / L4 / A100) for ai-hub.

Completes the free-GPU routing chain: Kaggle T4x2 -> Modal ($30/mo) -> Colab.
Enforces wall-clock preemption margin, optional hf_transfer acceleration, and
secret redaction on fatal errors.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time

from worker_wrapper import redact_secrets

_COLAB_MAX_SESSION_SEC = 43_200  # 12h theoretical cap; free sessions typically preempt earlier
_DEFAULT_WALL_MARGIN_SEC = 1_800
_MIN_SAFE_WALL_MARGIN_SEC = 600


def enable_hf_transfer_if_available() -> bool:
    """Enable HF_HUB_ENABLE_HF_TRANSFER=1 when hf_transfer is installed."""
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") is not None:
        return os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        return True
    return False


def resolve_wall_seconds(raw_margin: str | None = None) -> int:
    """Clamp wall-clock budget safely below Colab's session limit."""
    margin_str = (raw_margin if raw_margin is not None else os.environ.get("AI_HUB_WALL_MARGIN_SEC", "")).strip()
    margin = _DEFAULT_WALL_MARGIN_SEC
    if margin_str:
        try:
            margin = max(_MIN_SAFE_WALL_MARGIN_SEC, int(margin_str))
        except ValueError:
            margin = _DEFAULT_WALL_MARGIN_SEC
    return max(1_800, _COLAB_MAX_SESSION_SEC - margin)


def resolve_backend() -> str:
    raw = (os.environ.get("AI_HUB_BACKEND") or "colab_t4").strip()
    return raw or "colab_t4"


def main() -> int:
    start_ts = time.monotonic()
    enable_hf_transfer_if_available()
    backend = resolve_backend()
    max_wall_sec = resolve_wall_seconds()

    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[COLAB] CUDA GPU ready: {name} ({vram_gb:.1f} GB VRAM)", flush=True)
        elif os.environ.get("AI_HUB_ALLOW_CPU") != "1":
            raise RuntimeError("No CUDA GPU detected in Colab runtime (set AI_HUB_ALLOW_CPU=1 to override)")
    except ImportError:
        if os.environ.get("AI_HUB_ALLOW_CPU") != "1":
            raise

    os.environ.setdefault("AI_HUB_MAX_WALL_SECONDS", str(max_wall_sec))
    try:
        from engines.train_unsloth import run_qlora_worker

        run_qlora_worker(backend=backend)
        return 0
    except Exception as exc:
        print(f"[COLAB] ERROR: worker failed: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
        return 1
    finally:
        elapsed = int(time.monotonic() - start_ts)
        print(f"[COLAB] backend={backend} session_elapsed_sec={elapsed}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
