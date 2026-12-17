# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

"""Lightning.ai Studio Worker (T4/L4 — 4h auto-sleep, 22h/mo)."""

from __future__ import annotations

from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

from worker_wrapper import parse_wall_seconds, validate_worker_env
from engines.train_unsloth import run_qlora_worker


def main() -> None:
    validate_worker_env()
    run_qlora_worker(backend="lightning_l4", max_wall_seconds=parse_wall_seconds(13500))


if __name__ == "__main__":
    main()
