# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for key in ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO"):
    os.environ.setdefault(key, secrets.get_secret(key))

os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/kaggle/working/jax_cache")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, hf_hub_download
from worker_wrapper import run_resilient_job, sha256_file

api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = os.environ["HF_CKPT_REPO"]


def upload_ckpt(local_path: Path, remote_key: str) -> str:
    api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
    return f"hf://{repo_id}/ckpts/{remote_key}"


def load_ckpt(uri: str, expected_sha: str, dst: Path) -> None:
    prefix = f"hf://{repo_id}/"
    if not uri.startswith(prefix):
        raise ValueError(f"Unsupported checkpoint URI for {repo_id}: {uri}")
    rel = uri[len(prefix):]
    downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=os.environ["HF_TOKEN"]))
    if sha256_file(downloaded) != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch on {uri}")
    shutil.copyfile(downloaded, dst)


def train_step(cfg: dict[str, Any], step: int, batch_idx: list[int]) -> tuple[float, float]:
    if cfg.get("model_id") == "smoke-test":
        return 1.0 / (step + 1), 0.5
    raise RuntimeError("kaggle_tpu requires XLA/JAX training loop; route CUDA Unsloth jobs to kaggle_t4 or modal_l4/a100")


def save_ckpt(path: Path, step: int) -> None:
    path.write_bytes(f"kaggle-tpu-step-{step}".encode())


if __name__ == "__main__":
    run_resilient_job(
        backend="kaggle_tpu",
        worker_instance_id=f"kaggle-tpu-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=load_ckpt,
        max_wall_seconds=30600,
    )
