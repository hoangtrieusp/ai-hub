"""
marimo molab Worker (RTX Pro 6000 Blackwell — 96 GB VRAM, 12h cap)
SECURITY NOTE: molab notebooks are public-unlisted by default (like GitHub Gists).
NEVER hardcode tokens in this file — enter them at runtime via getpass or env vars!
"""
import getpass
import os
import socket
from pathlib import Path

from huggingface_hub import HfApi
from worker_wrapper import run_resilient_job


def _ensure_env(name: str, secret: bool = True) -> None:
    if not os.environ.get(name):
        os.environ[name] = getpass.getpass(f"Enter {name}: ") if secret else input(f"Enter {name}: ")


if __name__ == "__main__":
    _ensure_env("AI_HUB_URL", secret=False)
    _ensure_env("AI_HUB_WORKER_TOKEN", secret=True)
    _ensure_env("HF_TOKEN", secret=True)
    _ensure_env("HF_CKPT_REPO", secret=False)

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    def train_step(cfg, step, batch_idx):
        # 96 GB VRAM: ideal for 32B-70B QLoRA (Unsloth + Liger-Kernel)
        return 1.0 / (step + 1), 0.5

    def save_ckpt(path: Path, step: int) -> None:
        path.write_bytes(f"molab-96g-step-{step}".encode())

    run_resilient_job(
        backend="molab_96g",
        worker_instance_id=f"molab-96g-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        max_wall_seconds=41400,  # 11.5h safe cap (molab max 12h)
    )
