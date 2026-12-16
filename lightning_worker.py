"""
Lightning AI Studio Worker (T4 16 GB, ~15 credits/mo, 4h auto-restart safe cap)
Store secrets in Studio environment variables (AI_HUB_URL, AI_HUB_WORKER_TOKEN, HF_TOKEN, HF_CKPT_REPO).
"""
import os
import socket
from pathlib import Path

from huggingface_hub import HfApi
from worker_wrapper import run_resilient_job


if __name__ == "__main__":
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    def train_step(cfg, step, batch_idx):
        return 1.0 / (step + 1), 0.5

    def save_ckpt(path: Path, step: int) -> None:
        path.write_bytes(f"lightning-t4-step-{step}".encode())

    run_resilient_job(
        backend="lightning_t4",
        worker_instance_id=f"lightning-t4-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        max_wall_seconds=13500,  # 3h45m safe cap before 4h free Studio restart
    )
