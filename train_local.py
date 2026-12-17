# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass


def main() -> None:
    lock_file = Path(__file__).resolve().parent / ".local_4060.pid"
    try:
        parser = argparse.ArgumentParser(description="AI-Hub Local NVIDIA GPU Worker")
        parser.add_argument("--job-id", default=None, help="Optional specific job_id to claim")
        args = parser.parse_args()

        from worker_wrapper import parse_wall_seconds, validate_worker_env
        from engines.train_unsloth import run_qlora_worker

        validate_worker_env()
        wall_sec = parse_wall_seconds(34200)
        run_qlora_worker(backend="local_4060", max_wall_seconds=wall_sec, target_job_id=args.job_id)
    finally:
        try:
            pid_text = lock_file.read_text(encoding="utf-8").strip()
            if pid_text == str(os.getpid()):
                lock_file.unlink(missing_ok=True)
        except (OSError, UnicodeDecodeError):
            pass


if __name__ == "__main__":
    main()
