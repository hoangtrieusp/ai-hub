from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    run_qlora_worker(
        backend="lightning_t4",
        max_wall_seconds=int(os.environ.get("MAX_WALL_SECONDS") or "13500"),
    )
