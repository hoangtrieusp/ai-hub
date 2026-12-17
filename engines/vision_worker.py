# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import tempfile
import re
import math
import os
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    HfApi = None  # type: ignore[assignment]
    hf_hub_download = None  # type: ignore[assignment]
from worker_wrapper import run_resilient_job


_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")
_STRIP_ENV_KEYS = {"AI_HUB_ADMIN_TOKEN", "AI_HUB_WORKER_TOKEN"}
_BLOCKED_OVERRIDE_KEYS = {"LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "PATH", "AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "AI_HUB_ADMIN_TOKEN", "HF_TOKEN"}


def _safe_extract_zip(zip_path: str | Path, dest_dir: Path, max_bytes: int = 2 * 1024**3) -> None:
    dest_root = dest_dir.resolve()
    total_size = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in bundle: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in bundle: {info.filename}")
            total_size += info.file_size
            if total_size > max_bytes:
                raise ValueError("Bundle exceeds max uncompressed size")
        zf.extractall(dest_root)


def _extract_metric(report_path: Path, metric_key: str) -> float | None:
    if not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cur: Any = data
    for part in metric_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    if isinstance(cur, bool):
        return None
    try:
        val = float(cur)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _run_vision_stage(config: dict[str, Any]) -> float | None:
    hf_repo = os.environ["HF_CKPT_REPO"]
    hf_token = os.environ["HF_TOKEN"]
    bundle_hf_path = str(config["bundle_hf_path"])
    job_tag = str(config.get("job_tag") or Path(bundle_hf_path).stem)
    entrypoint = list(config["entrypoint"])
    if not entrypoint:
        raise ValueError("config.entrypoint must be a non-empty list")

    work_base = Path(os.environ.get("VISION_TMP_DIR") or (Path(tempfile.gettempdir()) / "ai_hub_vision")).resolve()
    if not _SAFE_ID_RE.match(job_tag) or job_tag in (".", "..") or ".." in job_tag:
        raise ValueError(f"Invalid job_tag: {job_tag!r}")
    work_root = (work_base / job_tag).resolve()
    if work_root == work_base or not work_root.is_relative_to(work_base):
        raise ValueError(f"Unsafe work_root: {work_root}")
    if work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)
    work_dir = work_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_rel = str(config.get("output_dir", "outputs"))
    output_dir = (work_dir / output_rel).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AI-HUB VISION] Downloading bundle {bundle_hf_path} from {hf_repo}...", flush=True)
    bundle_zip = hf_hub_download(
        repo_id=hf_repo,
        filename=bundle_hf_path,
        repo_type="model",
        token=hf_token,
    )
    with zipfile.ZipFile(bundle_zip, "r") as zf:
        zf.extractall(work_dir)

    cmd = [sys.executable if entrypoint[0] in ("python", "python3") else str(entrypoint[0])] + [
        str(a) for a in entrypoint[1:]
    ]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["AI_HUB_OUTPUT_DIR"] = str(output_dir)
    env.setdefault("AI_HUB_CACHE_DIR", "/cache")
    for k, v in (config.get("env") or {}).items():
        env[str(k)] = str(v)

    log_path = output_dir / "run.log"
    print(f"[AI-HUB VISION] Executing: {' '.join(cmd)} (cwd={work_dir})", flush=True)
    rc = -1
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
            rc = proc.wait()
    finally:
        try:
            if output_dir.exists() and any(output_dir.iterdir()):
                print(f"[AI-HUB VISION] Uploading artifacts to {hf_repo}/runs/{job_tag}...", flush=True)
                HfApi(token=hf_token).upload_folder(
                    folder_path=str(output_dir),
                    path_in_repo=f"runs/{job_tag}",
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message=f"vision artifacts {job_tag} (rc={rc})",
                )
        except Exception as up_exc:
            print(f"[AI-HUB VISION] Artifact upload warning: {up_exc}", flush=True)

    if rc != 0:
        raise RuntimeError(f"Vision job {job_tag} failed with exit code {rc}")

    metric_file = config.get("metric_file")
    metric_key = config.get("metric_key")
    score: float | None = None
    if metric_file and metric_key:
        score = _extract_metric(work_dir / str(metric_file), str(metric_key))
        print(f"[AI-HUB VISION] Extracted {metric_key} = {score}", flush=True)
    return score


def run_vision_worker(
    backend: str,
    max_wall_seconds: int = 42000,
    job_id: str | None = None,
) -> None:
    worker_id = f"{backend}-vis-{socket.gethostname()}"
    handlers = {
        "train": _run_vision_stage,
        "eval": _run_vision_stage,
        "proxy_search": _run_vision_stage,
    }
    run_resilient_job(
        backend=backend,
        worker_instance_id=worker_id,
        train_step_fn=lambda _cfg, _step, _batch: (0.0, 0.0),
        save_ckpt_fn=lambda _path, _step: None,
        upload_ckpt_fn=lambda _path, _name: "",
        stage_handlers=handlers,
        job_id=job_id,
        max_wall_seconds=max_wall_seconds,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--max-wall-seconds", type=int, default=42000)
    args = parser.parse_args()
    run_vision_worker(backend=args.backend, max_wall_seconds=args.max_wall_seconds, job_id=args.job_id)
