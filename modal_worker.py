# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

_REPO_ROOT = Path(__file__).resolve().parent

_L4_TIMEOUT_SEC = 43200
_A100_TIMEOUT_SEC = 14400
_DEFAULT_WALL_MARGIN_SEC = 900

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
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(str(_REPO_ROOT / "worker_wrapper.py"), "/root/worker_wrapper.py")
    .add_local_dir(str(_REPO_ROOT / "engines"), "/root/engines")
    .add_local_dir(str(_REPO_ROOT / "plugins"), "/root/plugins")
)

prefetch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub", "hf_transfer")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/root/.cache/huggingface",
        "PYTHONUNBUFFERED": "1",
    })
)

_ENV_KEYS_TO_STRIP = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")


def _strip_worker_env() -> None:
    for key in _ENV_KEYS_TO_STRIP:
        val = os.environ.get(key)
        if val is not None:
            os.environ[key] = val.strip()


def _parse_wall_margin_sec(default: int = _DEFAULT_WALL_MARGIN_SEC) -> int:
    raw = (os.environ.get("AI_HUB_WALL_MARGIN_SEC") or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"AI_HUB_WALL_MARGIN_SEC must be an integer, got {raw!r}") from exc
    if val < 60:
        raise ValueError(f"AI_HUB_WALL_MARGIN_SEC must be >= 60, got {val}")
    return val


def _compute_wall_cap(container_timeout_sec: int) -> int:
    margin = _parse_wall_margin_sec(_DEFAULT_WALL_MARGIN_SEC)
    return max(60, container_timeout_sec - margin)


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
    from huggingface_hub import constants as hf_constants, snapshot_download

    started_ts = time.monotonic()
    # P1-38: Do NOT include LocalEntryNotFoundError in permanent_errors so retry + hf_transfer fallback runs.
    try:
        from huggingface_hub.errors import RevisionNotFoundError
        permanent_errors: tuple[type[BaseException], ...] = (
            ValueError,
            RevisionNotFoundError,
        )
    except ImportError:
        permanent_errors = (ValueError,)

    if repo_type not in ("model", "dataset", "space"):
        raise ValueError(f"Unsupported repo_type: {repo_type!r}")

    try:
        hf_cache.reload()
    except Exception as exc:
        print(f"[modal_worker] hf_cache.reload warning: {exc}", file=sys.stderr, flush=True)

    orig_hf_transfer = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
    orig_hf_transfer_const = getattr(hf_constants, "HF_HUB_ENABLE_HF_TRANSFER", None)
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    last_exc: Exception | None = None
    local_dir: str | None = None
    _failed = False
    try:
        for attempt in range(1, 4):
            try:
                if attempt >= 2:
                    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
                    hf_constants.HF_HUB_ENABLE_HF_TRANSFER = False
                local_dir = snapshot_download(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    revision=revision,
                    ignore_patterns=ignore_patterns,
                    token=hf_token,
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                # P1-96: JSONDecodeError and UnicodeDecodeError inherit from ValueError; treat them as transient.
                is_transient_decode = isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
                if (not is_transient_decode and isinstance(exc, permanent_errors)) or status in (400, 401, 403, 404, 422, 451):
                    break
                if attempt < 3:
                    time.sleep(min(30, 2 ** attempt))

        if last_exc is not None or local_dir is None:
            raise RuntimeError(f"prefetch_hf failed for {repo_id}: {last_exc}") from last_exc
        return local_dir
    except BaseException:
        _failed = True
        raise
    finally:
        elapsed_sec = max(1, int(time.monotonic() - started_ts))
        print(f"[modal_worker] prefetch_hf({repo_id}) elapsed_sec={elapsed_sec}", flush=True)
        if orig_hf_transfer is None:
            os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
        else:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = orig_hf_transfer
        if orig_hf_transfer_const is not None:
            hf_constants.HF_HUB_ENABLE_HF_TRANSFER = orig_hf_transfer_const
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"[modal_worker] ERROR: hf_cache.commit failed: {exc}", file=sys.stderr, flush=True)
            if not _failed:
                raise RuntimeError(f"hf_cache.commit failed: {exc}") from exc


def _run_backend(backend: str, max_wall_cap: int, job_id: str | None = None) -> None:
    started_ts = time.monotonic()
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    _strip_worker_env()
    try:
        hf_cache.reload()
    except Exception as exc:
        print(f"[modal_worker] hf_cache.reload warning: {exc}", file=sys.stderr, flush=True)
    from worker_wrapper import parse_wall_seconds, validate_worker_env
    from engines.train_unsloth import run_qlora_worker

    _failed = False
    try:
        validate_worker_env()
        default_wall = max_wall_cap
        max_wall = min(parse_wall_seconds(default_wall), max_wall_cap)
        run_qlora_worker(backend=backend, max_wall_seconds=max_wall, job_id=job_id)
    except BaseException:
        _failed = True
        raise
    finally:
        elapsed_sec = max(1, int(time.monotonic() - started_ts))
        print(f"[modal_worker] {backend} container_elapsed_sec={elapsed_sec} job_id={job_id or 'auto'}", flush=True)
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"[modal_worker] ERROR: hf_cache.commit failed: {exc}", file=sys.stderr, flush=True)
            if not _failed:
                raise RuntimeError(f"hf_cache.commit failed: {exc}") from exc


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=_L4_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_l4(job_id: str | None = None) -> None:
    _run_backend("modal_l4", max_wall_cap=_compute_wall_cap(_L4_TIMEOUT_SEC), job_id=job_id)


# P0-18: Cap A100 container timeout to 4h (14400s) so a hung container can never blow the monthly budget pool.
@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8.0,
    memory=65536,
    timeout=_A100_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("ai-hub-secrets")],
    volumes={"/root/.cache/huggingface": hf_cache},
)
def run_a100(job_id: str | None = None) -> None:
    _run_backend("modal_a100", max_wall_cap=_compute_wall_cap(_A100_TIMEOUT_SEC), job_id=job_id)
