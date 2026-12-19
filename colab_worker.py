# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Google Colab Worker (T4 / L4 / A100) for ai-hub.

Completes the free-GPU routing chain: Kaggle T4x2 -> Modal ($30/mo) -> Colab.
Enforces wall-clock preemption margin, hf_xet acceleration (with RAM safety check),
SIGTERM/SIGINT cooperative shutdown signaling, and secret redaction on fatal errors.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import sys
import threading
import time

from worker_wrapper import redact_secrets

_COLAB_MAX_SESSION_SEC = 43_200  # 12h theoretical cap; free sessions typically preempt earlier
_DEFAULT_WALL_MARGIN_SEC = 1_800
_MIN_SAFE_WALL_MARGIN_SEC = 600
STOP_EVENT = threading.Event()


def _detect_ram_gb() -> float:
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except Exception:
        pass
    return 0.0


def enable_hf_acceleration() -> str:
    """Configure Hugging Face Hub acceleration using hf_xet (preferred in hub >= 1.x)."""
    if importlib.util.find_spec("hf_xet") is not None:
        if os.environ.get("HF_XET_HIGH_PERFORMANCE") is None and _detect_ram_gb() >= 32.0:
            os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        return "hf_xet"
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") is None and importlib.util.find_spec("hf_transfer") is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        return "hf_transfer"
    return "default"


def enable_hf_transfer_if_available() -> bool:
    """Backward-compatible wrapper returning True when hf_xet or hf_transfer is active."""
    return enable_hf_acceleration() != "default"


def install_signal_handlers() -> None:
    """Install thread-safe SIGTERM/SIGINT handlers to trigger graceful checkpointing."""
    def _on_signal(signum: int, _frame: object) -> None:
        STOP_EVENT.set()
        os.environ["AI_HUB_PREEMPT_REQUESTED"] = "1"

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass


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
    install_signal_handlers()
    accel = enable_hf_acceleration()
    backend = resolve_backend()
    max_wall_sec = resolve_wall_seconds()

    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[COLAB] CUDA GPU ready: {name} ({vram_gb:.1f} GB VRAM, hf_accel={accel})", flush=True)
        elif os.environ.get("AI_HUB_ALLOW_CPU") != "1":
            raise RuntimeError("No CUDA GPU detected in Colab runtime (set AI_HUB_ALLOW_CPU=1 to override)")
    except ImportError:
        if os.environ.get("AI_HUB_ALLOW_CPU") != "1":
            raise

    os.environ.setdefault("AI_HUB_MAX_WALL_SECONDS", str(max_wall_sec))
    try:
        from engines.train_unsloth import run_qlora_worker

        run_qlora_worker(backend=backend, max_wall_seconds=max_wall_sec)
        return 0
    except Exception as exc:
        print(f"[COLAB] ERROR: worker failed: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
        return 1
    finally:
        elapsed = int(time.monotonic() - start_ts)
        print(f"[COLAB] backend={backend} session_elapsed_sec={elapsed} preempted={STOP_EVENT.is_set()}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
