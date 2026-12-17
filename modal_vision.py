import modal

app = modal.App("ai-hub-vision")

vision_cache = modal.Volume.from_name("ai-hub-vision-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "scipy",
        "nibabel",
        "huggingface_hub",
        "hf_transfer",
        "python-dotenv",
        "requests",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "AI_HUB_CACHE_DIR": "/cache",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file("worker_wrapper.py", "/root/worker_wrapper.py")
    .add_local_dir("engines", "/root/engines")
)


def _run_backend(backend: str) -> None:
    import sys
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from engines.vision_worker import run_vision_worker
    try:
        run_vision_worker(backend=backend, max_wall_seconds=42000)
    finally:
        try:
            vision_cache.commit()
        except Exception:
            pass


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=43200,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/cache": vision_cache},
)
def run_l4() -> None:
    _run_backend("modal_l4")


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=65536,
    timeout=43200,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/cache": vision_cache},
)
def run_a100() -> None:
    _run_backend("modal_a100")
