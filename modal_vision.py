# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import email.utils
import hashlib
import os
import random
import shutil
import sys
import threading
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
        "XDG_CACHE_HOME": "/cache/xdg",
        "TIMM_CACHE_DIR": "/cache/timm",
        "MPLCONFIGDIR": "/cache/matplotlib",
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
    header_total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            if "\\" in info.filename:
                raise ValueError(f"Unsafe backslash in archive path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in archive: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            header_total += info.file_size
            if header_total > max_bytes:
                raise ValueError("Archive exceeds max uncompressed size")

        if header_total > 0:
            free_bytes = shutil.disk_usage(dest_root).free
            headroom = 16 * 1024 * 1024
            if free_bytes < header_total + headroom:
                raise OSError(
                    f"Insufficient disk space to extract archive: need ~{header_total + headroom} bytes, "
                    f"have {free_bytes} bytes"
                )

        written_total = 0
        for info in infos:
            target = (dest_root / info.filename).resolve()
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        written_total += len(chunk)
                        if written_total > max_bytes:
                            raise ValueError("Archive exceeds max uncompressed size")
                        dst.write(chunk)
            except BaseException:
                target.unlink(missing_ok=True)
                raise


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
    import time

    if retry_after:
        raw = retry_after.strip()
        try:
            wait = float(raw)
            if wait > 0:
                return min(60.0, wait)
        except ValueError:
            try:
                dt = email.utils.parsedate_to_datetime(raw)
                if dt is not None:
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=datetime.timezone.utc)
                    wait = dt.timestamp() - time.time()
                    if wait > 0:
                        return min(60.0, wait)
            except (TypeError, ValueError, OverflowError):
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

    expected_sha = (expected_sha256 or "").strip().lower() or None

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not overwrite:
        if expected_sha:
            if _sha256_file(dest_path).lower() == expected_sha:
                return dest_path
        elif dest_path.stat().st_size > 0:
            return dest_path

    part_path = dest_path.with_name(dest_path.name + ".part")
    if overwrite or (expected_sha and dest_path.exists()):
        part_path.unlink(missing_ok=True)
    last_exc: Exception | None = None
    expected_total: int | None = None
    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        retry_after: str | None = None
        expected_total = None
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
                    if expected_sha and _sha256_file(part_path).lower() == expected_sha:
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

                content_encoding = (resp.headers.get("Content-Encoding") or "").strip().lower()
                if existing > 0 and resp.status_code == 206:
                    if content_encoding in ("gzip", "br", "deflate"):
                        part_path.unlink(missing_ok=True)
                        last_exc = RuntimeError(
                            f"Unsupported Content-Encoding {content_encoding!r} on 206 partial response"
                        )
                        if attempt < max_retries:
                            time.sleep(_retry_sleep(attempt))
                            continue
                        break
                    content_range = resp.headers.get("Content-Range", "")
                    if content_range.startswith(f"bytes {existing}-"):
                        mode = "ab"
                        if "/" in content_range:
                            total_str = content_range.rsplit("/", 1)[1].strip()
                            if total_str.isdigit():
                                expected_total = int(total_str)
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
                    if not content_encoding or content_encoding == "identity":
                        cl_header = (resp.headers.get("Content-Length") or "").strip()
                        if cl_header.isdigit():
                            expected_total = int(cl_header)

                with part_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)

            if not part_path.exists():
                last_exc = RuntimeError(f"Prefetch produced no output file for {url}")
                if attempt < max_retries:
                    time.sleep(_retry_sleep(attempt))
                    continue
                break

            if expected_sha:
                actual = _sha256_file(part_path).lower()
                if actual != expected_sha:
                    part_path.unlink(missing_ok=True)
                    last_exc = RuntimeError(f"SHA-256 mismatch: expected {expected_sha}, got {actual}")
                    if attempt < max_retries:
                        time.sleep(_retry_sleep(attempt))
                        continue
                    break
            elif expected_total is not None:
                actual_size = part_path.stat().st_size
                if actual_size != expected_total:
                    part_path.unlink(missing_ok=True)
                    last_exc = RuntimeError(
                        f"Downloaded size mismatch: expected {expected_total} bytes, got {actual_size}"
                    )
                    if attempt < max_retries:
                        time.sleep(_retry_sleep(attempt))
                        continue
                    break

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

    os.replace(part_path, dest_path)
    return dest_path


def _reload_volume_safe(vol: Any, label: str = "vision_cache") -> None:
    try:
        vol.reload()
    except Exception as exc:
        print(f"[modal_vision] {label}.reload warning: {exc}", file=sys.stderr, flush=True)


def _commit_volume_safe(vol: Any, label: str = "vision_cache", *, raise_on_error: bool = False) -> bool:
    try:
        vol.commit()
        return True
    except Exception as exc:
        print(f"[modal_vision] ERROR: {label}.commit failed: {exc}", file=sys.stderr, flush=True)
        if raise_on_error:
            raise RuntimeError(f"{label}.commit failed: {exc}") from exc
        return False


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

    commit_lock = threading.Lock()
    dest_locks_guard = threading.Lock()
    dest_locks: dict[str, threading.Lock] = {}

    def _get_dest_lock(key: str) -> threading.Lock:
        with dest_locks_guard:
            lock = dest_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                dest_locks[key] = lock
            return lock

    def _one(entry: dict[str, Any]) -> str:
        url = str(entry["url"])
        dest_rel = str(entry["dest_rel"])
        sha = entry.get("expected_sha256")
        overwrite = bool(entry.get("overwrite", False))
        dest_path = _validate_cache_path(cache_root, dest_rel)
        extract_to_rel = entry.get("extract_to_rel")
        extract_dir = _validate_cache_path(cache_root, str(extract_to_rel)) if extract_to_rel else None

        lock_keys = [str(dest_path)]
        if extract_dir is not None and str(extract_dir) != str(dest_path):
            lock_keys.append(str(extract_dir))
        lock_keys.sort()

        with contextlib.ExitStack() as stack:
            for key in lock_keys:
                stack.enter_context(_get_dest_lock(key))
            final_path = _resumable_download(
                url,
                dest_path,
                expected_sha256=str(sha) if sha else None,
                max_retries=max_retries,
                timeout_s=timeout_s,
                overwrite=overwrite,
            )
            if extract_dir is not None:
                marker = extract_dir / ".ai_hub_extracted"
                zip_sha = _sha256_file(final_path)
                prev_sha = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
                if overwrite or prev_sha != zip_sha:
                    _safe_extract_zip(final_path, extract_dir)
                    marker.write_text(f"{zip_sha}\n", encoding="utf-8")
                return str(extract_dir)
            return str(final_path)

    ok = 0
    errors: list[dict[str, str]] = []
    commit_errors: list[str] = []
    since_commit = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_one, entry): entry for entry in items}
        for fut in concurrent.futures.as_completed(future_map):
            entry = future_map[fut]
            try:
                fut.result()
            except Exception as exc:
                errors.append({"dest_rel": str(entry.get("dest_rel", "")), "error": str(exc)[:300]})
                continue
            ok += 1
            with commit_lock:
                since_commit += 1
                if commit_fn is not None and since_commit >= commit_step:
                    since_commit = 0
                    try:
                        commit_fn()
                    except Exception as commit_exc:
                        msg = str(commit_exc)[:300]
                        commit_errors.append(msg)
                        print(
                            f"[modal_vision] ERROR: periodic volume commit failed: {msg}",
                            file=sys.stderr,
                            flush=True,
                        )

    with commit_lock:
        if commit_fn is not None and since_commit > 0:
            since_commit = 0
            try:
                commit_fn()
            except Exception as commit_exc:
                msg = str(commit_exc)[:300]
                commit_errors.append(msg)
                print(
                    f"[modal_vision] ERROR: final volume commit failed: {msg}",
                    file=sys.stderr,
                    flush=True,
                )

    return {
        "total": len(items),
        "ok": ok,
        "failed": len(errors),
        "errors": errors,
        "commit_errors": commit_errors,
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
    _failed = False
    try:
        final_path = _resumable_download(url, dest_path, expected_sha256=expected_sha256)
        if extract_to_rel:
            extract_dir = _validate_cache_path(Path("/cache"), extract_to_rel)
            marker = extract_dir / ".ai_hub_extracted"
            zip_sha = _sha256_file(final_path)
            prev_sha = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
            if prev_sha != zip_sha:
                _safe_extract_zip(final_path, extract_dir)
                marker.write_text(f"{zip_sha}\n", encoding="utf-8")
            return str(extract_dir)
        return str(final_path)
    except BaseException:
        _failed = True
        raise
    finally:
        commit_ok = _commit_volume_safe(vision_cache)
        if not commit_ok and not _failed:
            raise RuntimeError("vision_cache.commit failed")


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
    _failed = False
    try:
        return _prefetch_batch_local(
            items=items,
            cache_root=Path("/cache"),
            max_workers=max_workers,
            commit_every=commit_every,
            commit_fn=lambda: _commit_volume_safe(vision_cache, raise_on_error=True),
        )
    except BaseException:
        _failed = True
        raise
    finally:
        commit_ok = _commit_volume_safe(vision_cache)
        if not commit_ok and not _failed:
            raise RuntimeError("vision_cache.commit failed")


def _run_backend(backend: str) -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    _reload_volume_safe(vision_cache)
    from worker_wrapper import parse_wall_seconds, validate_worker_env
    from engines.vision_worker import run_vision_worker
    _failed = False
    try:
        validate_worker_env()
        max_wall = min(parse_wall_seconds(42000), 42600)
        run_vision_worker(
            backend=backend,
            max_wall_seconds=max_wall,
            cache_commit_fn=lambda: _commit_volume_safe(vision_cache, raise_on_error=True),
        )
    except BaseException:
        _failed = True
        raise
    finally:
        commit_ok = _commit_volume_safe(vision_cache)
        if not commit_ok and not _failed:
            raise RuntimeError("vision_cache.commit failed")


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
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    _reload_volume_safe(vision_cache)
    _failed = False
    try:
        hf_repo = (os.environ.get("HF_CKPT_REPO") or "").strip()
        hf_token = (os.environ.get("HF_TOKEN") or "").strip()
        if not hf_repo:
            raise RuntimeError("Missing required environment variable: HF_CKPT_REPO")
        if not hf_token:
            raise RuntimeError("Missing required environment variable: HF_TOKEN")

        data_cache = Path("/cache/hntrack_w4/mri_cache_w1")
        data_cache.mkdir(parents=True, exist_ok=True)
        bundle_zip: str | None = None
        last_dl_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                bundle_zip = hf_hub_download(
                    repo_id=hf_repo,
                    filename="bundles/hntrack-w4-v2l-6ch-v2.zip",
                    repo_type="model",
                    token=hf_token,
                )
                last_dl_exc = None
                break
            except Exception as exc:
                last_dl_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if isinstance(exc, ValueError) or status in (401, 403, 404):
                    raise
                if attempt < 3:
                    import time
                    delay = _retry_sleep(attempt)
                    print(
                        f"[modal_vision] prefetch_mri_cache hf_hub_download failed "
                        f"(attempt {attempt}/3): {exc}; retrying in {delay:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
        if last_dl_exc is not None or bundle_zip is None:
            raise RuntimeError(f"hf_hub_download failed after 3 attempts: {last_dl_exc}") from last_dl_exc
        with tempfile.TemporaryDirectory() as td:
            td_root = Path(td).resolve()
            _safe_extract_zip(Path(bundle_zip), td_root)
            src = (td_root / "run_w4.py").read_text(encoding="utf-8")
            ns: dict = {}
            marker = "with tempfile.TemporaryDirectory() as folder:"
            if marker not in src:
                raise ValueError(f"Expected marker not found in run_w4.py: {marker!r}")
            exec(src.split(marker, 1)[0], ns)
            cfg = ns["cfg"]
            cfg["cache_workers"] = 8
            for f, d in ns["sources"].items():
                p = (td_root / f).resolve()
                if not p.is_relative_to(td_root):
                    raise ValueError(f"Source path escapes temp dir: {f!r}")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(d, encoding="utf-8")
            td_root_str = str(td_root)
            sys.path.insert(0, td_root_str)
            try:
                sys.modules.pop("hntrack.volume_w1", None)
                from hntrack.volume_w1 import load_w1_cache
                train, dev = load_w1_cache(cfg["split"], data_cache, cfg)
            finally:
                if td_root_str in sys.path:
                    sys.path.remove(td_root_str)
        if len(train) == 0 or len(dev) == 0:
            raise RuntimeError(f"MRI cache split is empty: train={len(train)}, dev={len(dev)}")
        return f"MRI_CACHE_OK:train={len(train)}:dev={len(dev)}"
    except BaseException:
        _failed = True
        raise
    finally:
        commit_ok = _commit_volume_safe(vision_cache)
        if not commit_ok and not _failed:
            raise RuntimeError("vision_cache.commit failed")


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
