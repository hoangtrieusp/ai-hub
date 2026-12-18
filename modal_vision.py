# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import contextlib
import datetime
import email.utils
import hashlib
import ipaddress
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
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
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5
_DEFAULT_MAX_DOWNLOAD_BYTES = 10 * 1024**3
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_SECRET_REDACT_RE = re.compile(
    r"(?i)(Bearer\s+[A-Za-z0-9._\-~+/=]+|hf_[A-Za-z0-9]{8,}|gsk_[A-Za-z0-9]{8,}"
    r"|(?:token|key|secret|password|apikey|api_key)\s*[=:]\s*[^\s&;'\"]+)"
)
_STRIP_SUBPROCESS_SECRETS = {
    "HF_TOKEN",
    "AI_HUB_ADMIN_TOKEN",
    "AI_HUB_WORKER_TOKEN",
    "ALERT_WEBHOOK_SECRET",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
}


def _redact_secrets(text: Any) -> str:
    return _SECRET_REDACT_RE.sub("[REDACTED]", str(text))


def _rmtree_force(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return

    def _on_error(func: Any, p: str, _exc_info: Any) -> None:
        try:
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_error)


def _validate_cache_path(base_dir: Path, rel_path: str) -> Path:
    root = base_dir.resolve()
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Path escapes cache root: {rel_path!r}")

    def _norm(val: Path) -> str:
        txt = os.path.normpath(os.path.realpath(str(val)))
        prefix = chr(92) * 2 + "?" + chr(92)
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


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    max_bytes: int = 10 * 1024**3,
    max_entries: int = 50_000,
) -> None:
    dest_root = dest_dir.resolve()
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    header_total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"Archive exceeds max entry count ({len(infos)} > {max_entries})")
        for info in infos:
            if "\\" in info.filename:
                raise ValueError(f"Unsafe backslash in archive path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in archive: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            if not info.is_dir() and target == dest_root:
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            header_total += info.file_size
            if header_total > max_bytes:
                raise ValueError("Archive exceeds max uncompressed size")

        if header_total > 0:
            free_bytes = shutil.disk_usage(dest_root.parent).free
            headroom = 16 * 1024 * 1024
            if free_bytes < header_total + headroom:
                raise OSError(
                    f"Insufficient disk space to extract archive: need ~{header_total + headroom} bytes, "
                    f"have {free_bytes} bytes"
                )

        staging_dir = Path(tempfile.mkdtemp(dir=dest_root.parent, prefix=f".{dest_root.name}.", suffix=".tmp")).resolve()
        try:
            written_total = 0
            for info in infos:
                target = (staging_dir / info.filename).resolve()
                if not target.is_relative_to(staging_dir):
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
                if info.is_dir():
                    if target.exists() and not target.is_dir():
                        raise ValueError(f"Archive path collision (file vs dir): {info.filename}")
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target == staging_dir:
                    raise ValueError(f"Unsafe path in archive: {info.filename}")
                if target.exists() and target.is_dir():
                    raise ValueError(f"Archive path collision (dir vs file): {info.filename}")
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
                    if target != staging_dir and target.exists() and not target.is_dir():
                        target.unlink(missing_ok=True)
                    raise

            dest_root.mkdir(parents=True, exist_ok=True)
            for item in staging_dir.iterdir():
                dst_item = dest_root / item.name
                if dst_item.exists() or dst_item.is_symlink():
                    if dst_item.is_dir() and not dst_item.is_symlink():
                        _rmtree_force(dst_item)
                    else:
                        dst_item.unlink(missing_ok=True)
                shutil.move(str(item), str(dst_item))
        finally:
            _rmtree_force(staging_dir)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError(f"Prefetch URL must be plain https:// without credentials: {_redact_secrets(url)!r}")
    host = parsed.hostname
    port = parsed.port or 443
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"DNS resolution failed for prefetch host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"DNS resolution returned no addresses for prefetch host {host!r}")
    for _fam, _type, _proto, _canon, sockaddr in infos:
        ip_str = sockaddr[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ValueError(f"Prefetch host {host!r} resolved to non-global IP {ip_str!r}")


def _retry_sleep(attempt: int, retry_after: str | None = None) -> float:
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


def _get_following_validated_redirects(
    requests_mod: Any,
    url: str,
    headers: dict[str, str],
    timeout_s: tuple[float, float],
    max_redirects: int = _MAX_REDIRECTS,
) -> Any:
    current_url = url
    for _hop in range(max_redirects + 1):
        _validate_https_url(current_url)
        resp = requests_mod.get(
            current_url,
            headers=headers,
            stream=True,
            timeout=timeout_s,
            allow_redirects=False,
        )
        if resp.status_code in _REDIRECT_STATUSES:
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise ValueError(f"HTTP {resp.status_code} redirect missing Location header")
            current_url = urllib.parse.urljoin(current_url, location)
            continue
        return resp
    raise ValueError(f"Too many redirects (>{max_redirects}) for {_redact_secrets(url)}")


def _resumable_download(
    url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    max_retries: int = 5,
    timeout_s: tuple[float, float] = (15.0, 60.0),
    overwrite: bool = False,
    max_bytes: int = _DEFAULT_MAX_DOWNLOAD_BYTES,
) -> Path:
    if isinstance(max_retries, bool) or int(max_retries) < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries!r}")
    max_retries = int(max_retries)
    _validate_https_url(url)

    import requests

    expected_sha = (expected_sha256 or "").strip().lower() or None

    if dest_path.exists() and dest_path.is_dir():
        raise IsADirectoryError(f"Destination path is an existing directory: {dest_path}")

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
    if_range_validator: str | None = None
    downloaded_ok = False
    for attempt in range(1, max_retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers: dict[str, str] = {"Accept-Encoding": "identity"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            if if_range_validator:
                headers["If-Range"] = if_range_validator
        retry_after: str | None = None
        expected_total = None
        try:
            with _get_following_validated_redirects(requests, url, headers=headers, timeout_s=timeout_s) as resp:
                if resp.status_code == 416 and existing > 0:
                    if expected_sha and _sha256_file(part_path).lower() == expected_sha:
                        last_exc = None
                        downloaded_ok = True
                        break
                    part_path.unlink(missing_ok=True)
                    if_range_validator = None
                    last_exc = RuntimeError(f"HTTP 416 on stale partial file ({existing} bytes); restarting")
                    if attempt < max_retries:
                        time.sleep(_retry_sleep(attempt))
                        continue
                    break

                if resp.status_code in _RETRYABLE_STATUSES:
                    retry_after = resp.headers.get("Retry-After")
                    raise requests.HTTPError(f"HTTP {resp.status_code} for {_redact_secrets(url)}", response=resp)

                resp.raise_for_status()

                etag = (resp.headers.get("ETag") or "").strip()
                last_mod = (resp.headers.get("Last-Modified") or "").strip()
                if etag and not etag.startswith("W/"):
                    if_range_validator = etag
                elif last_mod:
                    if_range_validator = last_mod

                content_encoding = (resp.headers.get("Content-Encoding") or "").strip().lower()
                if resp.status_code == 206:
                    if content_encoding and content_encoding != "identity":
                        part_path.unlink(missing_ok=True)
                        last_exc = RuntimeError(
                            f"Unsupported Content-Encoding {content_encoding!r} on 206 partial response"
                        )
                        if attempt < max_retries:
                            time.sleep(_retry_sleep(attempt))
                            continue
                        break
                    content_range = (resp.headers.get("Content-Range") or "").strip()
                    cr_match = _CONTENT_RANGE_RE.match(content_range)
                    if not cr_match:
                        part_path.unlink(missing_ok=True)
                        last_exc = RuntimeError(f"Invalid Content-Range {content_range!r} on HTTP 206")
                        if attempt < max_retries:
                            time.sleep(_retry_sleep(attempt))
                            continue
                        break
                    cr_start = int(cr_match.group(1))
                    cr_end = int(cr_match.group(2))
                    cr_total_str = cr_match.group(3)
                    if cr_start != existing or cr_end < cr_start:
                        part_path.unlink(missing_ok=True)
                        last_exc = RuntimeError(
                            f"Unexpected Content-Range {content_range!r} for offset {existing}"
                        )
                        if attempt < max_retries:
                            time.sleep(_retry_sleep(attempt))
                            continue
                        break
                    if cr_total_str != "*":
                        expected_total = int(cr_total_str)
                        if expected_total > max_bytes:
                            part_path.unlink(missing_ok=True)
                            raise ValueError(
                                f"Remote file exceeds max download size ({expected_total} > {max_bytes})"
                            )
                    mode = "ab" if existing > 0 else "wb"
                else:
                    mode = "wb"
                    existing = 0
                    if not content_encoding or content_encoding == "identity":
                        cl_header = (resp.headers.get("Content-Length") or "").strip()
                        if cl_header.isdigit():
                            expected_total = int(cl_header)
                            if expected_total > max_bytes:
                                part_path.unlink(missing_ok=True)
                                raise ValueError(
                                    f"Remote file exceeds max download size ({expected_total} > {max_bytes})"
                                )

                written = existing
                with part_path.open(mode) as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            written += len(chunk)
                            if written > max_bytes:
                                raise ValueError(
                                    f"Download exceeded max size limit ({written} > {max_bytes})"
                                )
                            fh.write(chunk)

            if not part_path.exists():
                last_exc = RuntimeError(f"Prefetch produced no output file for {_redact_secrets(url)}")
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
            downloaded_ok = True
            break
        except ValueError:
            part_path.unlink(missing_ok=True)
            raise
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

    if last_exc is not None or not downloaded_ok:
        raise RuntimeError(
            f"Prefetch failed after {max_retries} attempts: {_redact_secrets(last_exc or 'incomplete download')}"
        ) from last_exc

    if not part_path.exists():
        raise RuntimeError(f"Prefetch produced no output file for {_redact_secrets(url)}")

    os.replace(part_path, dest_path)
    return dest_path


def _reload_volume_safe(vol: Any, label: str = "vision_cache") -> None:
    try:
        vol.reload()
    except Exception as exc:
        print(f"[modal_vision] {label}.reload warning: {_redact_secrets(exc)}", file=sys.stderr, flush=True)


def _commit_volume_safe(vol: Any, label: str = "vision_cache", *, raise_on_error: bool = False) -> bool:
    try:
        vol.commit()
        return True
    except Exception as exc:
        print(f"[modal_vision] ERROR: {label}.commit failed: {_redact_secrets(exc)}", file=sys.stderr, flush=True)
        if raise_on_error:
            raise RuntimeError(f"{label}.commit failed: {_redact_secrets(exc)}") from exc
        return False


class _PathOverlapLock:
    """Deadlock-free path lock blocking exact, ancestor, and descendant overlaps."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active: list[Path] = []

    @staticmethod
    def _overlaps(a: Path, b: Path) -> bool:
        return a == b or a.is_relative_to(b) or b.is_relative_to(a)

    @contextlib.contextmanager
    def acquire(self, paths: list[Path]):
        resolved = [p.resolve() for p in paths]
        with self._cond:
            while any(self._overlaps(r, active) for r in resolved for active in self._active):
                self._cond.wait()
            self._active.extend(resolved)
        try:
            yield
        finally:
            with self._cond:
                for r in resolved:
                    try:
                        self._active.remove(r)
                    except ValueError:
                        pass
                self._cond.notify_all()


def _prefetch_batch_local(
    items: list[dict[str, Any]],
    cache_root: Path = Path("/cache"),
    max_workers: int = 8,
    commit_every: int = 10,
    commit_fn: Any = None,
    max_retries: int = 5,
    timeout_s: tuple[float, float] = (15.0, 60.0),
) -> dict[str, Any]:
    """Download many files in parallel with bounded workers and chunked volume commits."""
    if not items:
        return {"total": 0, "ok": 0, "failed": 0, "errors": [], "commit_errors": []}

    workers = max(1, min(int(max_workers), 32))
    commit_step = max(1, int(commit_every))
    path_lock = _PathOverlapLock()

    def _one(entry: Any) -> str:
        if not isinstance(entry, dict):
            raise TypeError(f"Batch entry must be a dict, got {type(entry).__name__}")
        url = str(entry["url"])
        dest_rel = str(entry["dest_rel"])
        sha = entry.get("expected_sha256")
        overwrite = bool(entry.get("overwrite", False))
        dest_path = _validate_cache_path(cache_root, dest_rel)
        extract_to_rel = entry.get("extract_to_rel")
        extract_dir = _validate_cache_path(cache_root, str(extract_to_rel)) if extract_to_rel else None

        lock_paths = [dest_path]
        if extract_dir is not None and extract_dir != dest_path:
            lock_paths.append(extract_dir)

        with path_lock.acquire(lock_paths):
            dl_kwargs: dict[str, Any] = {
                "expected_sha256": str(sha) if sha else None,
                "max_retries": max_retries,
                "timeout_s": timeout_s,
                "overwrite": overwrite,
            }
            if "max_bytes" in entry and entry["max_bytes"] is not None:
                dl_kwargs["max_bytes"] = int(entry["max_bytes"])
            final_path = _resumable_download(url, dest_path, **dl_kwargs)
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

    def _do_commit(label: str) -> None:
        nonlocal since_commit
        if commit_fn is None or since_commit <= 0:
            return
        try:
            commit_fn()
            since_commit = 0
        except Exception as commit_exc:
            msg = _redact_secrets(commit_exc)[:300]
            commit_errors.append(msg)
            print(
                f"[modal_vision] ERROR: {label} volume commit failed: {msg}",
                file=sys.stderr,
                flush=True,
            )

    # Process in chunks of commit_step so no worker holds open files during commit().
    try:
        for chunk_start in range(0, len(items), commit_step):
            chunk = items[chunk_start : chunk_start + commit_step]
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(chunk)))
            interrupted = False
            try:
                future_map = {pool.submit(_one, entry): entry for entry in chunk}
                for fut in concurrent.futures.as_completed(future_map):
                    entry = future_map[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        dest_label = str(entry.get("dest_rel", "")) if isinstance(entry, dict) else "<non-dict>"
                        errors.append({"dest_rel": dest_label, "error": _redact_secrets(exc)[:300]})
                        continue
                    ok += 1
                    since_commit += 1
            except BaseException:
                interrupted = True
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            finally:
                if not interrupted:
                    pool.shutdown(wait=True)

            if since_commit >= commit_step:
                _do_commit("periodic")
    finally:
        if since_commit > 0:
            _do_commit("final")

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
    t0 = time.monotonic()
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
        elapsed = round(time.monotonic() - t0, 2)
        print(f"[modal_vision] prefetch_url wall_sec={elapsed}", flush=True)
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
    t0 = time.monotonic()
    _reload_volume_safe(vision_cache)
    _failed = False
    try:
        res = _prefetch_batch_local(
            items=items,
            cache_root=Path("/cache"),
            max_workers=max_workers,
            commit_every=commit_every,
            commit_fn=lambda: _commit_volume_safe(vision_cache, raise_on_error=True),
        )
        if res["total"] > 0 and res["ok"] == 0 and res["failed"] > 0:
            raise RuntimeError(
                f"prefetch_batch failed for all {res['total']} item(s); first error: {res['errors'][0]}"
            )
        return res
    except BaseException:
        _failed = True
        raise
    finally:
        elapsed = round(time.monotonic() - t0, 2)
        print(f"[modal_vision] prefetch_batch wall_sec={elapsed}", flush=True)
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
            cache_reload_fn=lambda: _reload_volume_safe(vision_cache),
        )
    except BaseException:
        _failed = True
        raise
    finally:
        commit_ok = _commit_volume_safe(vision_cache)
        if not commit_ok and not _failed:
            raise RuntimeError("vision_cache.commit failed")


def _sanitized_prefetch_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() not in _STRIP_SUBPROCESS_SECRETS}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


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
    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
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

        def _download_bundle(force: bool = False) -> str:
            last_dl_exc: Exception | None = None
            for attempt in range(1, 4):
                try:
                    return hf_hub_download(
                        repo_id=hf_repo,
                        filename="bundles/hntrack-w4-v2l-6ch-v2.zip",
                        repo_type="model",
                        token=hf_token,
                        **({"force_download": True} if force else {}),
                    )
                except Exception as exc:
                    last_dl_exc = exc
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    is_transient_val_err = isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
                    if (isinstance(exc, ValueError) and not is_transient_val_err) or status in (401, 403, 404):
                        raise
                    if attempt < 3:
                        delay = _retry_sleep(attempt)
                        print(
                            f"[modal_vision] prefetch_mri_cache hf_hub_download failed "
                            f"(attempt {attempt}/3): {_redact_secrets(exc)}; retrying in {delay:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(delay)
            raise RuntimeError(
                f"hf_hub_download failed after 3 attempts: {_redact_secrets(last_dl_exc)}"
            ) from last_dl_exc

        with tempfile.TemporaryDirectory() as td:
            td_root = Path(td).resolve()
            for dl_attempt in range(2):
                bundle_zip = _download_bundle(force=(dl_attempt > 0))
                try:
                    _safe_extract_zip(Path(bundle_zip), td_root)
                    break
                except zipfile.BadZipFile:
                    try:
                        Path(bundle_zip).unlink(missing_ok=True)
                    except OSError:
                        pass
                    if dl_attempt == 0:
                        print(
                            "[modal_vision] Corrupt cached MRI bundle zip; forcing re-download...",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    raise

            # Run bundle preprocessing in an isolated subprocess with all control-plane/HF secrets stripped.
            helper = (
                "import json, sys\n"
                "from pathlib import Path\n"
                "td_root = Path(sys.argv[1]).resolve()\n"
                "data_cache = Path(sys.argv[2]).resolve()\n"
                "src = (td_root / 'run_w4.py').read_text(encoding='utf-8')\n"
                "marker = 'with tempfile.TemporaryDirectory() as folder:'\n"
                "if marker not in src:\n"
                "    raise ValueError(f'Expected marker not found in run_w4.py: {marker!r}')\n"
                "ns = {}\n"
                "exec(src.split(marker, 1)[0], ns)\n"
                "cfg = ns['cfg']\n"
                "cfg['cache_workers'] = 8\n"
                "for f, d in ns['sources'].items():\n"
                "    p = (td_root / f).resolve()\n"
                "    if not p.is_relative_to(td_root):\n"
                "        raise ValueError(f'Source path escapes temp dir: {f!r}')\n"
                "    p.parent.mkdir(parents=True, exist_ok=True)\n"
                "    p.write_text(d, encoding='utf-8')\n"
                "sys.path.insert(0, str(td_root))\n"
                "from hntrack.volume_w1 import load_w1_cache\n"
                "train, dev = load_w1_cache(cfg['split'], data_cache, cfg)\n"
                "print('__MRI_CACHE_JSON__' + json.dumps({'train': len(train), 'dev': len(dev)}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", helper, str(td_root), str(data_cache)],
                cwd=str(td_root),
                env=_sanitized_prefetch_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                err_tail = _redact_secrets((proc.stderr or proc.stdout or "")[-1000:])
                raise RuntimeError(f"prefetch_mri_cache subprocess failed (rc={proc.returncode}): {err_tail}")
            result_line = ""
            for line in reversed((proc.stdout or "").splitlines()):
                if line.startswith("__MRI_CACHE_JSON__"):
                    result_line = line[len("__MRI_CACHE_JSON__"):]
                    break
            if not result_line:
                raise RuntimeError("prefetch_mri_cache subprocess did not emit result summary")
            counts = json.loads(result_line)
            n_train = int(counts["train"])
            n_dev = int(counts["dev"])

        if n_train == 0 or n_dev == 0:
            raise RuntimeError(f"MRI cache split is empty: train={n_train}, dev={n_dev}")
        return f"MRI_CACHE_OK:train={n_train}:dev={n_dev}"
    except BaseException:
        _failed = True
        raise
    finally:
        elapsed = round(time.monotonic() - t0, 2)
        print(f"[modal_vision] prefetch_mri_cache wall_sec={elapsed}", flush=True)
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
