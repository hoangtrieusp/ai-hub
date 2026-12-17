import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-wall-seconds", type=int, default=int(os.environ.get("MAX_WALL_SECONDS") or "34200"))
    parser.add_argument("--job-id", type=str, default=None)
    args = parser.parse_args()
    try:
        run_qlora_worker(backend="local_4060", max_wall_seconds=max(60, args.max_wall_seconds), job_id=args.job_id)
    finally:
        pid_file = REPO_ROOT / ".local_4060.pid"
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except Exception:
            pass
