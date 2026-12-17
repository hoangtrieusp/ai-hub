# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Any

from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for key in ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO"):
    existing = (os.environ.get(key) or "").strip()
    if existing:
        os.environ[key] = existing
    else:
        try:
            os.environ[key] = (secrets.get_secret(key) or "").strip()
        except Exception as exc:
            raise RuntimeError(f"Missing required Kaggle secret: {key}") from exc

os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/kaggle/working/jax_cache")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import HfApi, hf_hub_download
from worker_wrapper import parse_wall_seconds, run_resilient_job, sha256_file, validate_worker_env

validate_worker_env()
api = HfApi(token=os.environ["HF_TOKEN"].strip())
repo_id = os.environ["HF_CKPT_REPO"].strip()


def upload_ckpt(local_path: Path, remote_key: str) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"ckpts/{remote_key}",
                repo_id=repo_id,
                repo_type="model",
            )
            return f"hf://{repo_id}/ckpts/{remote_key}"
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Failed to upload checkpoint {remote_key} after 3 attempts") from last_exc


def load_ckpt(uri: str, expected_sha: str, dst: Path) -> None:
    prefix = f"hf://{repo_id}/"
    if not uri.startswith(prefix):
        raise ValueError(f"Unsupported checkpoint URI for {repo_id}: {uri}")
    rel = uri[len(prefix):]
    if not rel or rel.startswith("/") or "\\" in rel or ".." in Path(rel).parts:
        raise ValueError(f"Invalid checkpoint path in URI: {uri}")
    downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=os.environ["HF_TOKEN"].strip()))
    if sha256_file(downloaded) != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch on {uri}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copyfile(downloaded, tmp_dst)
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise


def train_step(cfg: dict[str, Any], step: int, batch_idx: list[int]) -> tuple[float, float]:
    model_id = str(cfg.get("model_id") or "").strip()
    if model_id != "smoke-test":
        raise RuntimeError(
            f"Unsupported model_id for kaggle_tpu: {model_id!r}. "
            "kaggle_tpu currently supports 'smoke-test' only; route CUDA Unsloth jobs to kaggle_t4 or modal_l4/a100."
        )
    return 1.0 / (step + 1), 0.5


def save_ckpt(path: Path, step: int) -> None:
    path.write_bytes(f"kaggle-tpu-step-{step}".encode())


if __name__ == "__main__":
    validate_worker_env()
    run_resilient_job(
        backend="kaggle_tpu",
        worker_instance_id=f"kaggle-tpu-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=load_ckpt,
        max_wall_seconds=parse_wall_seconds(30600),
    )
