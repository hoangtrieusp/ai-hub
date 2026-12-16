"""Local RTX 4060 8GB Worker Entrypoint (invoked by dispatch.py)."""
import os
import socket
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from huggingface_hub import HfApi
from worker_wrapper import run_resilient_job


def upload_ckpt(local_path: Path, remote_key: str) -> str:
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]
    api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
    return f"hf://{repo_id}/ckpts/{remote_key}"


def train_step(cfg, step, batch_idx):
    # Plug in Unsloth 4-bit / Liger-Kernel / QZO step for RTX 4060 8GB
    return 1.0 / (step + 1), 0.5


def save_ckpt(path: Path, step: int) -> None:
    path.write_bytes(f"local-4060-step-{step}".encode())


if __name__ == "__main__":
    try:
        run_resilient_job(
            backend="local_4060",
            worker_instance_id=f"local-4060-{socket.gethostname()}",
            train_step_fn=train_step,
            save_ckpt_fn=save_ckpt,
            upload_ckpt_fn=upload_ckpt,
            max_wall_seconds=34200,  # 9.5h overnight window
        )
    finally:
        Path(".local_4060.pid").unlink(missing_ok=True)
