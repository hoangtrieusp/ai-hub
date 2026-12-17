# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import random
import sys
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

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

_RETRYABLE_STATUSES = {429, 502, 503, 504}


def _validate_cache_path(base_dir: Path, rel_path: str) -> Path:
    root = base_dir.resolve()
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Path escapes cache root: {rel_path!r}")
    def _norm(val: Path) -> str:
        txt = os.path.normpath(os.path.realpath(str(val)))
        prefix = chr(92)*2 + "?" + chr(92)
        if os.name == "nt" and txt.startswith(prefix):
            txt = txt[4:]
        return os.path.normcase(txt)
    target = (root / rel).resolve()
    norm_root = _norm(root)
    norm_target = _norm(target)
    try:
        if norm_target == norm_root or os.path.commonpath([norm_root, norm_target]) != norm_root:
            raise ValueError(f"Path escapes cache root: {rel_path!r}")
    except ValueError as exc:
        raise ValueError(f"Path escapes cache root: {rel_path!r}") from exc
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


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Prefetch URL must be plain https:// without credentials: {url!r}")


def _retry_sleep(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            wait = float(retry_after.strip())
            if wait > 0:
                return min(60.0, wait)
        except ValueError:
            pass
    base = min(60.0, float(2 ** attempt))
    return random.uniform(0.5, 1.5) * base


def _resumable_download(
    url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    max_retries: int = 5,
    timeout_s: tuple[float, float] = (15.0, 60.0),
    overwrite: bool = False,
) -> Path:
    _validate_https_url(url)

    import time
    import requests

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not overwrite:
        if expected_sha256:
            if _sha256_file(dest_path).lower() == expected_sha256.strip().lower():
                return dest_path
        elif dest_path.stat().st_size > 0:
            return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        retry_after: str | None = None
        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=timeout_s,
                allow_redirects=True,
            ) as resp:
                # Ensure redirects stayed on plain https:// without credentials
                for hist in resp.history:
                    if hist.url:
                        _validate_https_url(hist.url)
                if resp.url:
                    _validate_https_url(resp.url)

                if resp.status_code == 416 and existing > 0:
                    if expected_sha256 and _sha256_file(part_path).lower() == expected_sha256.strip().lower():
                        last_exc = None
                        break
                    # Cannot confirm stale .part file matches remote; restart from byte 0
                    part_path.unlink(missing_ok=True)
                    last_exc = RuntimeError(f"HTTP 416 on stale partial file ({existing} bytes); restarting")
                    if attempt < max_retries:
                        time.sleep(_retry_sleep(attempt))
                        continue
                    break

                if resp.status_code in _RETRYABLE_STATUSES:
                    retry_after = resp.headers.get("Retry-After")
                    raise requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)

                resp.raise_for_status()

                if existing > 0 and resp.status_code == 206:
                    content_range = resp.headers.get("Content-Range", "")
                    if content_range.startswith(f"bytes {existing}-"):
                        mode = "ab"
                    else:
                        # Server returned an unexpected range; restart cleanly
                        part_path.unlink(missing_ok=True)
                        last_exc = RuntimeError(f"Unexpected Content-Range {content_range!r} for offset {existing}")
                        if attempt < max_retries:
                            time.sleep(_retry_sleep(attempt))
                            continue
                        break
                else:
                    mode = "wb"

                with part_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            last_exc = None
            break
        except requests.HTTPError as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status not in _RETRYABLE_STATUSES:
                break
            if attempt < max_retries:
                time.sleep(_retry_sleep(attempt, retry_after))
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(_retry_sleep(attempt, retry_after))

    if last_exc is not None:
        raise RuntimeError(f"Prefetch failed after {max_retries} attempts: {last_exc}") from last_exc

    if not part_path.exists():
        raise RuntimeError(f"Prefetch produced no output file for {url}")

    if expected_sha256:
        actual = _sha256_file(part_path).lower()
        if actual != expected_sha256.strip().lower():
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")

    os.replace(part_path, dest_path)
    return dest_path


def _reload_volume_safe(vol: Any, label: str = "vision_cache") -> None:
    try:
        vol.reload()
    except Exception as exc:
        print(f"[modal_vision] {label}.reload warning: {exc}", file=sys.stderr)


def _commit_volume_safe(vol: Any, label: str = "vision_cache") -> None:
    try:
        vol.commit()
    except Exception as exc:
        print(f"[modal_vision] {label}.commit failed: {exc}", file=sys.stderr)


def _prefetch_batch_local(
    items: list[dict[str, Any]],
    cache_root: Path = Path("/cache"),
    max_workers: int = 8,
    commit_every: int = 10,
    commit_fn: Any = None,
    max_retries: int = 5,
    timeout_s: tuple[float, float] = (15.0, 60.0),
) -> dict[str, Any]:
    """Download many files in parallel with bounded workers and periodic volume commits."""
    if not items:
        return {"total": 0, "ok": 0, "failed": 0, "errors": []}

    workers = max(1, min(int(max_workers), 32))
    commit_step = max(1, int(commit_every))

    def _one(entry: dict[str, Any]) -> str:
        url = str(entry["url"])
        dest_rel = str(entry["dest_rel"])
        sha = entry.get("expected_sha256")
        dest_path = _validate_cache_path(cache_root, dest_rel)
        final_path = _resumable_download(
            url,
            dest_path,
            expected_sha256=str(sha) if sha else None,
            max_retries=max_retries,
            timeout_s=timeout_s,
            overwrite=bool(entry.get("overwrite", False)),
        )
        extract_to_rel = entry.get("extract_to_rel")
        if extract_to_rel:
            extract_dir = _validate_cache_path(cache_root, str(extract_to_rel))
            marker = extract_dir / ".ai_hub_extracted"
            if not marker.exists():
                _safe_extract_zip(final_path, extract_dir)
                marker.write_text("ok\n", encoding="utf-8")
            return str(extract_dir)
        return str(final_path)

    ok = 0
    errors: list[dict[str, str]] = []
    since_commit = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_one, entry): entry for entry in items}
        for fut in concurrent.futures.as_completed(future_map):
            entry = future_map[fut]
            try:
                fut.result()
                ok += 1
                since_commit += 1
                if commit_fn is not None and since_commit >= commit_step:
                    commit_fn()
                    since_commit = 0
            except Exception as exc:
                errors.append({"dest_rel": str(entry.get("dest_rel", "")), "error": str(exc)[:300]})

    if commit_fn is not None and since_commit > 0:
        commit_fn()

    return {
        "total": len(items),
        "ok": ok,
        "failed": len(errors),
        "errors": errors,
    }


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
    _reload_volume_safe(vision_cache)
    dest_path = _validate_cache_path(Path("/cache"), dest_rel)
    try:
        final_path = _resumable_download(url, dest_path, expected_sha256=expected_sha256)
        if extract_to_rel:
            extract_dir = _validate_cache_path(Path("/cache"), extract_to_rel)
            marker = extract_dir / ".ai_hub_extracted"
            if not marker.exists():
                _safe_extract_zip(final_path, extract_dir)
                marker.write_text("ok\n", encoding="utf-8")
            return str(extract_dir)
        return str(final_path)
    finally:
        _commit_volume_safe(vision_cache)


@app.function(
    image=prefetch_image,
    cpu=4.0,
    memory=8192,
    timeout=7200,
    volumes={"/cache": vision_cache},
)
def prefetch_batch(
    items: list[dict[str, Any]],
    max_workers: int = 8,
    commit_every: int = 10,
) -> dict[str, Any]:
    """CPU-only parallel batch prefetch into Modal persistent Volume with periodic commits."""
    _reload_volume_safe(vision_cache)
    try:
        return _prefetch_batch_local(
            items=items,
            cache_root=Path("/cache"),
            max_workers=max_workers,
            commit_every=commit_every,
            commit_fn=lambda: _commit_volume_safe(vision_cache),
        )
    finally:
        _commit_volume_safe(vision_cache)


def _run_backend(backend: str) -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    _reload_volume_safe(vision_cache)
    from engines.vision_worker import run_vision_worker
    try:
        run_vision_worker(
            backend=backend,
            max_wall_seconds=42000,
            cache_commit_fn=lambda: _commit_volume_safe(vision_cache),
        )
    finally:
        _commit_volume_safe(vision_cache)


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
