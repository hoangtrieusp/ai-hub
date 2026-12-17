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
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/root/.cache/huggingface"})
    .add_local_file("worker_wrapper.py", "/root/worker_wrapper.py")
    .add_local_dir("engines", "/root/engines")
    .add_local_dir("plugins", "/root/plugins")
)


def _run_backend(backend: str) -> None:
    import sys
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from engines.train_unsloth import run_qlora_worker
    try:
        run_qlora_worker(backend=backend, max_wall_seconds=82800)
    finally:
        try:
            hf_cache.commit()
        except Exception:
            pass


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
