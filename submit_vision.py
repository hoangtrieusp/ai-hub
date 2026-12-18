# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import re
import socket
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_a, **_kw): return False
try:
    from huggingface_hub import HfApi, snapshot_download
except ImportError:
    HfApi = None  # type: ignore[assignment]
    snapshot_download = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")

_SKIP_DIRS_LOWER = {"__pycache__", ".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", "node_modules"}
_SKIP_FILES_LOWER = {
    ".env",
    ".env.local",
    ".ds_store",
    "credentials.json",
    ".netrc",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    ".npmrc",
    ".pypirc",
}
_SKIP_SUFFIXES_LOWER = {".pem", ".key", ".p12", ".pfx"}
_VALID_FALLBACKS = {"modal_l4", "modal_a100", "none", ""}
_VALID_STAGES = {"train", "eval", "proxy_search"}
_MAX_BUNDLE_BYTES = 500 * 1024 * 1024
_MAX_BUNDLE_ENTRIES = 50_000
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(req.full_url, code, f"Blocked HTTP {code} redirect", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _validate_job_id(job_id: str) -> None:
    if not isinstance(job_id, str) or not _SAFE_ID_RE.match(job_id) or job_id in (".", "..") or ".." in job_id:
        raise ValueError(f"Invalid job_id: {job_id!r}")


_METADATA_HOSTS = {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
}
_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
}


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj in _METADATA_IPS
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _validate_hub_url(url: str) -> str:
    if not isinstance(url, str):
        raise ValueError(f"AI_HUB_URL must be a string: {url!r}")
    cleaned = url.strip().rstrip("/")
    if not cleaned or any(ord(c) < 32 for c in cleaned):
        raise ValueError(f"Invalid AI_HUB_URL: {url!r}")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"AI_HUB_URL must use http:// or https://: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"AI_HUB_URL must not contain credentials: {url!r}")
    host = (parsed.hostname or "").strip().rstrip(".").lower()
    if not host:
        raise ValueError(f"Invalid AI_HUB_URL (missing hostname): {url!r}")
    if host in _METADATA_HOSTS:
        raise ValueError(f"AI_HUB_URL host {host!r} is a blocked metadata hostname")
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if _is_blocked_ip(literal_ip):
            raise ValueError(f"AI_HUB_URL host {host!r} is a blocked/non-public IP")
        return cleaned
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"DNS resolution failed for AI_HUB_URL host {host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"DNS resolution returned no addresses for AI_HUB_URL host {host!r}")
    for _fam, _type, _proto, _canon, sockaddr in infos:
        ip_str = sockaddr[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_blocked_ip(ip_obj):
            raise ValueError(f"AI_HUB_URL host {host!r} resolved to blocked/non-public IP {ip_str!r}")
    return cleaned


def _require_env(name: str) -> str:
    val = (os.environ.get(name) or "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def _normalize_posix_rel_path(raw: str, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string")
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{label} must not be empty")
    if any(ord(c) < 32 for c in cleaned):
        raise ValueError(f"Invalid control character in {label}: {raw!r}")
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(f"{label} must be a relative path: {raw!r}")
    parts = PurePosixPath(cleaned).parts
    if not parts or ".." in parts:
        raise ValueError(f"Unsafe {label}: {raw!r}")
    return cleaned


def _is_secret_or_skipped_rel(rel_parts: tuple[str, ...]) -> bool:
    if not rel_parts:
        return False
    for part in rel_parts[:-1]:
        if part.lower() in _SKIP_DIRS_LOWER:
            return True
    name_l = rel_parts[-1].lower()
    if name_l in _SKIP_FILES_LOWER or name_l.startswith(".env.") or name_l.startswith("id_rsa"):
        return True
    suffix_l = PurePosixPath(name_l).suffix.lower()
    if suffix_l in _SKIP_SUFFIXES_LOWER:
        return True
    return False


def _zip_dir(src_dir: Path, dest_zip: Path, max_bytes: int = _MAX_BUNDLE_BYTES) -> None:
    total_bytes = 0
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_symlink():
                print(f"[SUBMIT] WARNING: Skipping symlink in bundle: {p}", file=sys.stderr, flush=True)
                continue
            if not p.is_file():
                continue
            rel = p.relative_to(src_dir)
            if _is_secret_or_skipped_rel(rel.parts):
                continue
            size = p.stat().st_size
            total_bytes += size
            if total_bytes > max_bytes:
                raise ValueError(f"Bundle exceeds max size limit ({max_bytes // (1024 * 1024)} MB): {rel.as_posix()}")
            zf.write(p, arcname=rel.as_posix())


def _validate_prebuilt_zip(bundle: Path, max_bytes: int = _MAX_BUNDLE_BYTES) -> None:
    bundle_size = bundle.stat().st_size
    if bundle_size > max_bytes:
        raise ValueError(f"Bundle exceeds max size limit ({max_bytes // (1024 * 1024)} MB): {bundle}")
    total_uncompressed = 0
    with zipfile.ZipFile(bundle, "r") as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_BUNDLE_ENTRIES:
            raise ValueError(f"Bundle zip exceeds max entry count ({len(infos)} > {_MAX_BUNDLE_ENTRIES})")
        for info in infos:
            if "\\" in info.filename:
                raise ValueError(f"Unsafe backslash in bundle zip path: {info.filename!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in bundle zip: {info.filename!r}")
            posix = PurePosixPath(info.filename)
            if info.filename.startswith("/") or ".." in posix.parts:
                raise ValueError(f"Unsafe path in bundle zip: {info.filename!r}")
            if not info.is_dir() and _is_secret_or_skipped_rel(posix.parts):
                raise ValueError(f"Refusing secret/disallowed file in bundle zip: {info.filename!r}")
            total_uncompressed += info.file_size
            if total_uncompressed > max_bytes:
                raise ValueError(
                    f"Bundle zip uncompressed size exceeds limit ({max_bytes // (1024 * 1024)} MB): {bundle}"
                )


def _parse_extra_env(pairs: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Invalid --env entry (expected KEY=VAL): {pair!r}")
        k, v = pair.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty key in --env entry: {pair!r}")
        env[k] = v
    return env


def submit_job(
    job_id: str,
    project: str,
    backend: str,
    bundle: Path,
    entrypoint: list[str],
    stage: str = "train",
    max_steps: int = 9000,
    output_dir: str = "outputs",
    metric_file: str = "",
    metric_key: str = "",
    extra_env: dict[str, str] | None = None,
    fallback_backend: str = "",
    auto_dispatch: bool = True,
) -> dict:
    _validate_job_id(job_id)
    if not isinstance(project, str) or not project.strip():
        raise ValueError(f"project must be a non-empty string, got {project!r}")
    project_clean = project.strip()
    if not isinstance(stage, str) or stage.strip() not in _VALID_STAGES:
        raise ValueError(f"Invalid vision stage {stage!r}; expected one of {sorted(_VALID_STAGES)}")
    stage_clean = stage.strip()
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError(f"max_steps must be a positive integer, got {max_steps!r}")
    fb = (fallback_backend or "").strip()
    if fb not in _VALID_FALLBACKS:
        raise ValueError(f"Invalid fallback backend {fallback_backend!r}; expected one of {sorted(_VALID_FALLBACKS)}")
    if not entrypoint or not all(isinstance(a, str) and a.strip() for a in entrypoint):
        raise ValueError("entrypoint must be a non-empty command")
    output_dir_posix = _normalize_posix_rel_path(output_dir, "output_dir")
    metric_file_posix = _normalize_posix_rel_path(metric_file, "metric_file", allow_empty=True)
    if not bundle.exists():
        raise FileNotFoundError(f"Bundle path does not exist: {bundle}")
    if not bundle.is_dir() and not zipfile.is_zipfile(bundle):
        raise ValueError(f"Bundle file is not a valid readable .zip archive: {bundle}")
    if not bundle.is_dir():
        _validate_prebuilt_zip(bundle, max_bytes=_MAX_BUNDLE_BYTES)

    if HfApi is None:
        raise RuntimeError("Install huggingface_hub to use submit_vision.py")

    hf_repo = _require_env("HF_CKPT_REPO")
    hf_token = _require_env("HF_TOKEN")
    hub_url = _validate_hub_url(_require_env("AI_HUB_URL"))
    admin_token = _require_env("AI_HUB_ADMIN_TOKEN")

    # Preflight check: proceed ONLY on HTTP 404 so we never upload on auth/server/network errors or duplicates.
    check_req = urllib.request.Request(
        f"{hub_url}/jobs/{urllib.parse.quote(job_id, safe='')}",
        headers={
            "Authorization": f"Bearer {admin_token}",
            "User-Agent": "AI-Hub-Submit/2.0",
        },
        method="GET",
    )
    try:
        with _NO_REDIRECT_OPENER.open(check_req, timeout=10) as check_resp:
            if check_resp.status == 200:
                raise RuntimeError(f"Job {job_id!r} already exists on {hub_url}; aborting before bundle upload")
            raise RuntimeError(
                f"Unexpected preflight HTTP {check_resp.status} for {job_id!r} on {hub_url}; aborting before upload"
            )
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            pass
        else:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Preflight check failed (HTTP {exc.code}) on {hub_url}: {body}") from exc
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise RuntimeError(f"Preflight check failed on {hub_url}: {exc}") from exc

    bundle_hf_path = f"bundles/{job_id}-{uuid.uuid4().hex[:8]}.zip"
    hf_api = HfApi(token=hf_token)
    if bundle.is_dir():
        with tempfile.TemporaryDirectory() as td:
            zip_path = Path(td) / f"{job_id}.zip"
            _zip_dir(bundle, zip_path)
            hf_api.upload_file(
                path_or_fileobj=str(zip_path),
                path_in_repo=bundle_hf_path,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"bundle {job_id}",
            )
    else:
        hf_api.upload_file(
            path_or_fileobj=str(bundle),
            path_in_repo=bundle_hf_path,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"bundle {job_id}",
        )
    print(f"[SUBMIT] Uploaded bundle -> {hf_repo}/{bundle_hf_path}", flush=True)

    config = {
        "engine": "vision",
        "job_tag": job_id,
        "bundle_hf_path": bundle_hf_path,
        "entrypoint": entrypoint,
        "output_dir": output_dir_posix,
        "metric_file": metric_file_posix,
        "metric_key": metric_key,
        "env": extra_env or {},
    }
    payload = {
        "job_id": job_id,
        "project": project_clean,
        "stage": stage_clean,
        "target_backend": backend,
        "fallback_backend": None if fb in ("", "none") else fb,
        "max_steps": max_steps,
        "config": config,
    }
    req = urllib.request.Request(
        f"{hub_url}/jobs",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {admin_token}",
            "Content-Type": "application/json",
            "User-Agent": "AI-Hub-Submit/2.0",
        },
        method="POST",
    )
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=20) as resp:
            raw_body = resp.read().decode("utf-8")
            res = json.loads(raw_body)
            if not isinstance(res, dict):
                raise RuntimeError(f"POST /jobs returned non-object JSON: {type(res).__name__}")
    except BaseException as post_exc:
        try:
            hf_api.delete_file(
                path_in_repo=bundle_hf_path,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"cleanup failed bundle {job_id}",
            )
        except Exception as del_exc:
            print(
                f"[SUBMIT] WARNING: failed to delete orphaned bundle {bundle_hf_path}: {del_exc}",
                file=sys.stderr,
                flush=True,
            )
        if isinstance(post_exc, urllib.error.HTTPError):
            body = post_exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"POST /jobs failed with HTTP {post_exc.code}: {body}") from post_exc
        if isinstance(post_exc, (json.JSONDecodeError, UnicodeDecodeError, http.client.HTTPException, urllib.error.URLError)):
            raise RuntimeError(f"POST /jobs failed: {post_exc}") from post_exc
        raise

    print(f"[SUBMIT] Enqueued job {job_id} on {backend}: {res}", flush=True)

    if auto_dispatch:
        import dispatch
        print(f"[SUBMIT] Dispatching {job_id}...", flush=True)
        try:
            dispatch_res = dispatch.dispatch_once(hub_url, admin_token)
        except Exception as disp_exc:
            raise RuntimeError(f"auto_dispatch failed for {job_id}: {disp_exc}") from disp_exc
        if dispatch_res is False or getattr(dispatch, "_LAST_DISPATCH_ERRORS", 0) > 0:
            raise RuntimeError(f"auto_dispatch failed for {job_id}")
    return res


def download_artifacts(job_id: str, dest: Path) -> Path:
    _validate_job_id(job_id)
    dest_root = dest.resolve()
    out = (dest_root / "runs" / job_id).resolve()
    if not out.is_relative_to(dest_root):
        raise ValueError(f"Artifact path escapes dest: {out}")
    if snapshot_download is None:
        raise RuntimeError("Install huggingface_hub to use submit_vision.py")
    hf_repo = _require_env("HF_CKPT_REPO")
    hf_token = _require_env("HF_TOKEN")
    dest_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="model",
        token=hf_token,
        allow_patterns=f"runs/{job_id}/**",
        local_dir=str(dest_root),
    )
    if not out.exists() or not any(p.is_file() for p in out.rglob("*")):
        raise RuntimeError(f"No artifacts matched runs/{job_id}/** in {hf_repo}")
    print(f"[DOWNLOAD] Saved artifacts to {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit or download AI-HUB Vision/Script jobs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("run", help="Upload bundle, enqueue job, and dispatch")
    p_sub.add_argument("--job-id", required=True)
    p_sub.add_argument("--project", default="hntrack")
    p_sub.add_argument("--backend", default="modal_a100", choices=["modal_a100", "modal_l4"])
    p_sub.add_argument("--fallback", default=None)
    p_sub.add_argument("--bundle", required=True, help="Local directory or .zip file")
    p_sub.add_argument("--entrypoint", nargs="+", required=True)
    p_sub.add_argument("--stage", default="train")
    p_sub.add_argument("--max-steps", type=int, default=9000)
    p_sub.add_argument("--output-dir", default="outputs")
    p_sub.add_argument("--metric-file", default="")
    p_sub.add_argument("--metric-key", default="")
    p_sub.add_argument("--env", action="append", default=[], help="Extra env var KEY=VAL (repeatable)")
    p_sub.add_argument("--no-dispatch", action="store_true")

    p_dl = sub.add_parser("download", help="Download completed job artifacts from HF Hub")
    p_dl.add_argument("--job-id", required=True)
    p_dl.add_argument("--dest", required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        raw_fb = (args.fallback or "").strip() if args.fallback is not None else ""
        resolved_fb = "" if (not raw_fb or raw_fb == args.backend) else raw_fb
        try:
            submit_job(
                job_id=args.job_id,
                project=args.project,
                backend=args.backend,
                bundle=Path(args.bundle),
                entrypoint=args.entrypoint,
                stage=args.stage,
                max_steps=args.max_steps,
                output_dir=args.output_dir,
                metric_file=args.metric_file,
                metric_key=args.metric_key,
                extra_env=_parse_extra_env(args.env),
                fallback_backend=resolved_fb,
                auto_dispatch=not args.no_dispatch,
            )
        except Exception as exc:
            print(f"[SUBMIT] ERROR: {exc}", file=sys.stderr, flush=True)
            sys.exit(1)
    elif args.cmd == "download":
        download_artifacts(args.job_id, Path(args.dest))


if __name__ == "__main__":
    main()
