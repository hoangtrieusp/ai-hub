from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    try:
        run_qlora_worker(backend="local_4060", max_wall_seconds=34200)
    finally:
        Path(".local_4060.pid").unlink(missing_ok=True)
