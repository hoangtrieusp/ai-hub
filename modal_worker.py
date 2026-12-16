"""
Modal Detached Worker (L4 / A100) with persistent HF cache Volume.
Deploy secret first:
  modal secret create ai-hub-secrets AI_HUB_URL=... AI_HUB_WORKER_TOKEN=... HF_TOKEN=... HF_CKPT_REPO=...
"""

import modal

app = modal.App("ai-hub-worker")

hf_cache = modal.Volume.from_name("ai-hub-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "safetensors", "huggingface_hub", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_file("worker_wrapper.py", "/root/worker_wrapper.py")
)


def _run_backend(backend: str) -> None:
    import os
    import socket
    from pathlib import Path
    from huggingface_hub import HfApi, hf_hub_download
    from worker_wrapper import run_resilient_job, sha256_file

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    def load_ckpt(uri: str, expected_sha: str, dst: Path) -> None:
        rel = uri.split(f"hf://{repo_id}/", 1)[1]
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=os.environ["HF_TOKEN"]))
        if sha256_file(downloaded) != expected_sha:
            raise RuntimeError("Checkpoint SHA-256 mismatch")
        dst.write_bytes(downloaded.read_bytes())

    def dummy_train_step(cfg, step, batch_idx):
        # Replace with your Unsloth / Liger-Kernel step
        return 1.0 / (step + 1), 0.5

    def dummy_save(path: Path, step: int) -> None:
        path.write_bytes(f"ckpt-step-{step}".encode())

    run_resilient_job(
        backend=backend,
        worker_instance_id=f"{backend}-{socket.gethostname()}",
        train_step_fn=dummy_train_step,
        save_ckpt_fn=dummy_save,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=load_ckpt,
        max_wall_seconds=82800,  # 23h safe cap (Modal max 24h)
    )


@app.function(
    image=image,
    gpu="L4",
    cpu=2.0,
    memory=8192,
    timeout=86400,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_l4() -> None:
    _run_backend("modal_l4")


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4.0,
    memory=16384,
    timeout=86400,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_a100() -> None:
    _run_backend("modal_a100")
