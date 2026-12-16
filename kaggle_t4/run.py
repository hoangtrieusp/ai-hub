"""Kaggle 2x T4 Batch Worker Entrypoint (11.5h safe cap before hard 12h SIGKILL)."""
import os
import socket
from pathlib import Path

from kaggle_secrets import UserSecretsClient  # type: ignore

secrets = UserSecretsClient()
for key in ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO"):
    os.environ.setdefault(key, secrets.get_secret(key))

os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")

from huggingface_hub import HfApi  # noqa: E402
from worker_wrapper import run_resilient_job  # noqa: E402

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = os.environ["HF_CKPT_REPO"]


def upload_ckpt(local_path: Path, remote_key: str) -> str:
    api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
    return f"hf://{repo_id}/ckpts/{remote_key}"


def train_step(cfg, step, batch_idx):
    # Plug in your PyTorch / Unsloth / Liger-Kernel step here
    return 1.0 / (step + 1), 0.5


def save_ckpt(path: Path, step: int) -> None:
    path.write_bytes(f"kaggle-t4-step-{step}".encode())


if __name__ == "__main__":
    run_resilient_job(
        backend="kaggle_t4",
        worker_instance_id=f"kaggle-t4-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        max_wall_seconds=41400,  # 11.5h safe cap
    )
