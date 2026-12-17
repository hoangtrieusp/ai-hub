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


def _ensure_env(name: str, secret: bool = True) -> None:
    if (os.environ.get(name) or "").strip():
        return
    is_notebook = "ipykernel" in sys.modules or bool(os.environ.get("COLAB_RELEASE_TAG"))
    if not sys.stdin.isatty() and not is_notebook:
        raise RuntimeError(f"Missing required environment variable in non-interactive mode: {name}")
    try:
        val = (getpass.getpass(f"Enter {name}: ") if secret else input(f"Enter {name}: ")).strip()
    except (EOFError, OSError) as exc:
        raise RuntimeError(f"Could not read required environment variable interactively: {name}") from exc
    if not val:
        raise RuntimeError(f"Required environment variable cannot be empty: {name}")
    os.environ[name] = val


def main() -> None:
    _ensure_env("AI_HUB_URL", secret=False)
    _ensure_env("AI_HUB_WORKER_TOKEN", secret=True)
    _ensure_env("HF_TOKEN", secret=True)
    _ensure_env("HF_CKPT_REPO", secret=False)
    validate_worker_env()
    run_qlora_worker(backend="molab_gpu", max_wall_seconds=parse_wall_seconds(41400))


if __name__ == "__main__":
    main()
