import argparse
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-wall-seconds", type=int, default=int(os.environ.get("MAX_WALL_SECONDS", "34200")))
    args = parser.parse_args()
    try:
        run_qlora_worker(backend="local_4060", max_wall_seconds=max(60, args.max_wall_seconds))
    finally:
        Path(".local_4060.pid").unlink(missing_ok=True)
