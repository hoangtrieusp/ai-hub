# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import os
import sys
import urllib.parse
import zipfile
from pathlib import Path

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
        "HF_HOME": "/cache/huggingface",
        "TORCH_HOME": "/cache/torch",
        "ZERO_STEP_TIMEOUT_SEC": "300",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file("worker_wrapper.py", "/root/worker_wrapper.py")
    .add_local_dir("engines", "/root/engines")
)

prefetch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("requests")
    .env({"PYTHONUNBUFFERED": "1"})
)


def _validate_cache_path(base_dir: Path, rel_path: str) -> Path:
    root = base_dir.resolve()
    target = (root / rel_path).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"Path escapes cache root: {rel_path!r}")
    return target


def _safe_extract_zip(zip_path: Path, dest_dir: Path, max_bytes: int = 10 * 1024**3) -> None:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in archive: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            total += info.file_size
            if total > max_bytes:
                raise ValueError("Archive exceeds max uncompressed size")
        zf.extractall(dest_root)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resumable_download(
    url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    max_retries: int = 5,
    timeout_s: tuple[float, float] = (15.0, 60.0),
) -> Path:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Prefetch URL must be plain https:// without credentials: {url!r}")

    import time
    import requests

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and expected_sha256:
        if _sha256_file(dest_path).lower() == expected_sha256.strip().lower():
            return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout_s) as resp:
                if resp.status_code == 416 and existing > 0:
                    break
                resp.raise_for_status()
                if existing > 0 and resp.status_code == 200:
                    mode = "wb"
                elif existing > 0 and resp.status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                with part_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(30, 2 ** attempt))

    if last_exc is not None:
        raise RuntimeError(f"Prefetch failed after {max_retries} attempts: {last_exc}") from last_exc

    if expected_sha256:
        actual = _sha256_file(part_path).lower()
        if actual != expected_sha256.strip().lower():
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")

    os.replace(part_path, dest_path)
    return dest_path


@app.function(
    image=prefetch_image,
    cpu=2.0,
    memory=4096,
    timeout=7200,
    volumes={"/cache": vision_cache},
)
def prefetch_url(
    url: str,
    dest_rel: str,
    expected_sha256: str | None = None,
    extract_to_rel: str | None = None,
) -> str:
    """CPU-only resumable prefetch into Modal persistent Volume (avoids idling GPU on network)."""
    dest_path = _validate_cache_path(Path("/cache"), dest_rel)
    try:
        final_path = _resumable_download(url, dest_path, expected_sha256=expected_sha256)
        if extract_to_rel:
            extract_dir = _validate_cache_path(Path("/cache"), extract_to_rel)
            _safe_extract_zip(final_path, extract_dir)
            return str(extract_dir)
        return str(final_path)
    finally:
        try:
            vision_cache.commit()
        except Exception as exc:
            print(f"[modal_vision] vision_cache.commit failed: {exc}", file=sys.stderr)


def _run_backend(backend: str) -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from engines.vision_worker import run_vision_worker
    try:
        run_vision_worker(backend=backend, max_wall_seconds=42000)
    finally:
        try:
            vision_cache.commit()
        except Exception as exc:
            print(f"[modal_vision] vision_cache.commit failed: {exc}", file=sys.stderr)


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    timeout=3600,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/cache": vision_cache},
)
def prefetch_mri_cache() -> str:
    """Download & preprocess all 120 mid-RT MRI bundles on cheap CPU into /cache/hntrack_w4/mri_cache_w1."""
    import os
    import sys
    import tempfile
    import zipfile
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    data_cache = Path("/cache/hntrack_w4/mri_cache_w1")
    data_cache.mkdir(parents=True, exist_ok=True)
    bundle_zip = hf_hub_download(
        repo_id=os.environ["HF_CKPT_REPO"],
        filename="bundles/hntrack-w4-v2l-6ch-v2.zip",
        repo_type="model",
        token=os.environ["HF_TOKEN"],
    )
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(td)
        src = (Path(td) / "run_w4.py").read_text(encoding="utf-8")
        ns: dict = {}
        marker = "with tempfile.TemporaryDirectory() as folder:"
        exec(src.split(marker)[0], ns)
        cfg = ns["cfg"]
        cfg["cache_workers"] = 8
        for f, d in ns["sources"].items():
            p = Path(td) / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(d, encoding="utf-8")
        sys.path.insert(0, td)
        from hntrack.volume_w1 import load_w1_cache
        train, dev = load_w1_cache(cfg["split"], data_cache, cfg)
    vision_cache.commit()
    return f"MRI_CACHE_OK:train={len(train)}:dev={len(dev)}"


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
