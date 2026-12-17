# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import time

import modal

app = modal.App("ai-hub-worker")

hf_cache = modal.Volume.from_name("ai-hub-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "setuptools", "wheel", "packaging", "ninja",
        "torch", "transformers", "safetensors", "huggingface_hub", "hf_transfer", "python-dotenv",
        "trl", "datasets", "peft", "accelerate", "bitsandbytes",
    )
    .pip_install("unsloth", "liger-kernel", extra_options="--no-build-isolation")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/root/.cache/huggingface",
        "ZERO_STEP_TIMEOUT_SEC": "300",
    })
    .add_local_file("worker_wrapper.py", "/root/worker_wrapper.py")
    .add_local_dir("engines", "/root/engines")
    .add_local_dir("plugins", "/root/plugins")
)

prefetch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
)


@app.function(
    image=prefetch_image,
    cpu=2.0,
    memory=8192,
    timeout=7200,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def prefetch_hf(
    repo_id: str,
    repo_type: str = "model",
    revision: str | None = None,
    ignore_patterns: list[str] | None = None,
) -> str:
    """CPU-only Hugging Face cache pre-warm into Modal persistent Volume."""
    import os
    from huggingface_hub import snapshot_download

    if repo_type not in ("model", "dataset", "space"):
        raise ValueError(f"Unsupported repo_type: {repo_type!r}")

    last_exc: Exception | None = None
    local_dir: str | None = None
    for attempt in range(1, 4):
        try:
            if attempt >= 2:
                os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            local_dir = snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=revision,
                ignore_patterns=ignore_patterns,
                token=os.environ.get("HF_TOKEN") or None,
            )
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(min(30, 2 ** attempt))

    if last_exc is not None or local_dir is None:
        raise RuntimeError(f"prefetch_hf failed for {repo_id}: {last_exc}") from last_exc

    # Explicit commit on success path so callers never launch GPU against an uncommitted cache.
    hf_cache.commit()
    return local_dir


def _run_backend(backend: str) -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    try:
        hf_cache.reload()
    except Exception as exc:
        print(f"[modal_worker] hf_cache.reload warning: {exc}", file=sys.stderr)
    from worker_wrapper import parse_wall_seconds, validate_worker_env
    from engines.train_unsloth import run_qlora_worker
    try:
        validate_worker_env()
        run_qlora_worker(backend=backend, max_wall_seconds=parse_wall_seconds(82800))
    finally:
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"[modal_worker] hf_cache.commit failed: {exc}", file=sys.stderr)


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=86400,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_l4() -> None:
    _run_backend("modal_l4")


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=65536,
    timeout=86400,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_a100() -> None:
    _run_backend("modal_a100")
