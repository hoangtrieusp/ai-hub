# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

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

from dispatch import dispatch_once


_SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".mypy_cache", ".pytest_cache", "node_modules"}
_SKIP_FILES = {".env", ".env.local", ".DS_Store"}
_MAX_BUNDLE_BYTES = 500 * 1024 * 1024


def _require_env(name: str) -> str:
    val = (os.environ.get(name) or "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def _zip_dir(src_dir: Path, dest_zip: Path, max_bytes: int = _MAX_BUNDLE_BYTES) -> None:
    total_bytes = 0
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(src_dir)
            if any(part in _SKIP_DIRS for part in rel.parts) or p.name in _SKIP_FILES or p.name.startswith(".env."):
                continue
            size = p.stat().st_size
            total_bytes += size
            if total_bytes > max_bytes:
                raise ValueError(f"Bundle exceeds max size limit ({max_bytes // (1024 * 1024)} MB): {rel.as_posix()}")
            zf.write(p, arcname=rel.as_posix())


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
    if HfApi is None:
        raise RuntimeError("Install huggingface_hub to use submit_vision.py")

    hf_repo = _require_env("HF_CKPT_REPO")
    hf_token = _require_env("HF_TOKEN")
    hub_url = _require_env("AI_HUB_URL").rstrip("/")
    admin_token = _require_env("AI_HUB_ADMIN_TOKEN")

    bundle_hf_path = f"bundles/{job_id}.zip"
    if bundle.is_dir():
        with tempfile.TemporaryDirectory() as td:
            zip_path = Path(td) / f"{job_id}.zip"
            _zip_dir(bundle, zip_path)
            HfApi(token=hf_token).upload_file(
                path_or_fileobj=str(zip_path),
                path_in_repo=bundle_hf_path,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"bundle {job_id}",
            )
    else:
        HfApi(token=hf_token).upload_file(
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
        "output_dir": output_dir,
        "metric_file": metric_file,
        "metric_key": metric_key,
        "env": extra_env or {},
    }
    payload = {
        "job_id": job_id,
        "project": project,
        "stage": stage,
        "target_backend": backend,
        "fallback_backend": fallback_backend or None,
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
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"POST /jobs failed with HTTP {exc.code}: {body}") from exc

    print(f"[SUBMIT] Enqueued job {job_id} on {backend}: {res}", flush=True)

    if auto_dispatch:
        print(f"[SUBMIT] Dispatching {job_id}...", flush=True)
        dispatch_once(hub_url, admin_token)
    return res


def download_artifacts(job_id: str, dest: Path) -> Path:
    if snapshot_download is None:
        raise RuntimeError("Install huggingface_hub to use submit_vision.py")
    hf_repo = _require_env("HF_CKPT_REPO")
    hf_token = _require_env("HF_TOKEN")
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="model",
        token=hf_token,
        allow_patterns=f"runs/{job_id}/**",
        local_dir=str(dest),
    )
    out = dest / "runs" / job_id
    print(f"[DOWNLOAD] Saved artifacts to {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit or download AI-HUB Vision/Script jobs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("run", help="Upload bundle, enqueue job, and dispatch")
    p_sub.add_argument("--job-id", required=True)
    p_sub.add_argument("--project", default="hntrack")
    p_sub.add_argument("--backend", default="modal_a100", choices=["modal_a100", "modal_l4"])
    p_sub.add_argument("--fallback", default="modal_l4")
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
            fallback_backend=args.fallback,
            auto_dispatch=not args.no_dispatch,
        )
    elif args.cmd == "download":
        download_artifacts(args.job_id, Path(args.dest))


if __name__ == "__main__":
    main()
