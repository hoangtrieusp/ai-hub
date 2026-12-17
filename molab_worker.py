from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines.train_unsloth import run_qlora_worker


def _ensure_env(name: str, secret: bool = True) -> None:
    if not os.environ.get(name):
        os.environ[name] = getpass.getpass(f"Enter {name}: ") if secret else input(f"Enter {name}: ")


if __name__ == "__main__":
    _ensure_env("AI_HUB_URL", secret=False)
    _ensure_env("AI_HUB_WORKER_TOKEN", secret=True)
    _ensure_env("HF_TOKEN", secret=True)
    _ensure_env("HF_CKPT_REPO", secret=False)

    run_qlora_worker(
        backend="molab_96g",
        max_wall_seconds=int(os.environ.get("MAX_WALL_SECONDS") or "41400"),
    )
