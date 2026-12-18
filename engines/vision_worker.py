# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import queue
import re
import math
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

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
_STEP_RE = re.compile(
    r"\b(?:step|epoch|iter(?:ation)?|batch)\s*"
    r"(?:"
    r"=\s*(\d+)"
    r"|\[\s*(\d+)\s*(?:/\s*\d+)?\s*\]"
    r"|[:\s]\s*(\d+)(?:\s*/\s*\d+|\s*,|\s*$|(?:\s*[:;|\-]|\s+)\s*(?:of|loss|lr|grad|val|eval|train|acc|dice|mem|tok|sec|ms|it/s|s/it|done|batch|step|epoch|iter(?:ation)?)\b)"
    r")",
    re.IGNORECASE,
)
_STRIP_ENV_KEYS = {"AI_HUB_ADMIN_TOKEN", "AI_HUB_WORKER_TOKEN"}
_BLOCKED_OVERRIDE_KEYS = {
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PATH",
    "AI_HUB_URL",
    "AI_HUB_WORKER_TOKEN",
    "AI_HUB_ADMIN_TOKEN",
    "HF_TOKEN",
    "AI_HUB_ALLOW_SLOW_INIT",
    "ZERO_STEP_TIMEOUT_SEC",
    "AI_HUB_CACHE_DIR",
    "HF_HOME",
    "TORCH_HOME",
    "HF_CKPT_REPO",
    "CUDA_VISIBLE_DEVICES",
    "PYTHONHOME",
    "PYTHONSTARTUP",
}


def _safe_extract_zip(zip_path: str | Path, dest_dir: Path, max_bytes: int = 2 * 1024**3) -> None:
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    header_total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        for info in infos:
            if "\\" in info.filename:
                raise ValueError(f"Unsafe backslash in bundle path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in bundle: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in bundle: {info.filename}")
            header_total += info.file_size
            if header_total > max_bytes:
                raise ValueError("Bundle exceeds max uncompressed size")

        if header_total > 0:
            free_bytes = shutil.disk_usage(dest_root).free
            headroom = 16 * 1024 * 1024
            if free_bytes < header_total + headroom:
                raise OSError(
                    f"Insufficient disk space to extract bundle: need ~{header_total + headroom} bytes, "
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
                            raise ValueError("Bundle exceeds max uncompressed size")
                        dst.write(chunk)
            except BaseException:
                if target != dest_root:
                    target.unlink(missing_ok=True)
                raise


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


def _sanitize_child_env(base_env: dict[str, str], overrides: dict[str, Any] | None = None, output_dir: Path | None = None) -> dict[str, str]:
    env = dict(base_env)
    for k in _STRIP_ENV_KEYS:
        env.pop(k, None)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    if output_dir is not None:
        env["AI_HUB_OUTPUT_DIR"] = str(output_dir)
    env.setdefault("AI_HUB_CACHE_DIR", "/cache")
    for k, v in (overrides or {}).items():
        key = str(k)
        if key.upper() in _BLOCKED_OVERRIDE_KEYS:
            print(f"[AI-HUB VISION] Ignoring blocked env override: {key}", flush=True)
            continue
        env[key] = str(v)
    return env


def _terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        return
    deadline = time.monotonic() + max(0.5, grace_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        elif os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except OSError:
                proc.kill()
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def _retry_call(fn: Callable[[], Any], label: str, max_attempts: int = 3, base_delay: float = 2.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            if isinstance(exc, ValueError) or status in (401, 403, 404):
                raise
            if attempt < max_attempts:
                delay = min(30.0, base_delay * (2 ** (attempt - 1)))
                print(f"[AI-HUB VISION] {label} failed (attempt {attempt}/{max_attempts}): {exc}; retrying in {delay:.1f}s", flush=True)
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _parse_step_from_line(line: str) -> int | None:
    m = _STEP_RE.search(line)
    if not m:
        return None
    raw = m.group(1) or m.group(2) or m.group(3)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _run_subprocess_monitored(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    max_wall_seconds: int | None = None,
    zero_step_timeout_sec: int | None = None,
    idle_timeout_sec: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    start_ts = time.monotonic()
    last_output_ts = start_ts
    max_seen_step = 0
    exit_seen_ts: float | None = None
    log_write_failed = False

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    assert proc.stdout is not None
    out_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                out_q.put(raw_line)
        finally:
            out_q.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    eof = False
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            while True:
                now = time.monotonic()
                if should_stop is not None and should_stop():
                    _terminate_process_group(proc)
                    raise KeyboardInterrupt("Stop requested while vision subprocess running")
                if max_wall_seconds is not None and max_wall_seconds > 0 and (now - start_ts) >= max_wall_seconds:
                    _terminate_process_group(proc)
                    raise TimeoutError(f"Vision subprocess exceeded max_wall_seconds={max_wall_seconds}")
                if (
                    zero_step_timeout_sec is not None
                    and zero_step_timeout_sec > 0
                    and max_seen_step <= 0
                    and (now - start_ts) >= zero_step_timeout_sec
                ):
                    _terminate_process_group(proc)
                    raise TimeoutError(
                        f"Vision subprocess stayed at step 0 for {int(now - start_ts)}s "
                        f"(ZERO_STEP_TIMEOUT_SEC={zero_step_timeout_sec})"
                    )
                if (
                    idle_timeout_sec is not None
                    and idle_timeout_sec > 0
                    and (now - last_output_ts) >= idle_timeout_sec
                ):
                    _terminate_process_group(proc)
                    raise TimeoutError(
                        f"Vision subprocess produced no output for {int(now - last_output_ts)}s "
                        f"(IDLE_OUTPUT_TIMEOUT_SEC={idle_timeout_sec})"
                    )
                try:
                    item = out_q.get(timeout=0.5)
                except queue.Empty:
                    if proc.poll() is not None:
                        if eof:
                            break
                        if exit_seen_ts is None:
                            exit_seen_ts = time.monotonic()
                        elif (time.monotonic() - exit_seen_ts) >= 5.0:
                            break
                    continue
                if item is None:
                    eof = True
                    if proc.poll() is not None:
                        break
                    continue
                last_output_ts = time.monotonic()
                step_val = _parse_step_from_line(item)
                if step_val is not None and step_val > max_seen_step:
                    max_seen_step = step_val
                sys.stdout.write(item)
                sys.stdout.flush()
                if not log_write_failed:
                    try:
                        lf.write(item)
                        if "\r" in item:
                            lf.flush()
                    except OSError as exc:
                        log_write_failed = True
                        print(f"[AI-HUB VISION] WARNING: log write failed ({exc}); continuing without file log", file=sys.stderr, flush=True)
        try:
            return proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            return proc.poll() if proc.poll() is not None else -1
    except BaseException:
        _terminate_process_group(proc)
        raise


def _run_vision_stage(
    config: dict[str, Any],
    *,
    stage: str | None = None,
    max_wall_seconds: int = 42000,
    should_stop: Callable[[], bool] | None = None,
    cache_commit_fn: Callable[[], None] | None = None,
) -> float | None:
    if HfApi is None or hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required for vision_worker")

    stage_start_ts = time.monotonic()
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
    if work_root.exists() and config.get("clean_work_dir", True):
        shutil.rmtree(work_root, ignore_errors=True)
    work_dir = work_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_rel = str(config.get("output_dir", "outputs"))
    output_dir = (work_dir / output_rel).resolve()
    if not output_dir.is_relative_to(work_dir.resolve()):
        raise ValueError(f"output_dir escapes work_dir: {output_rel!r}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AI-HUB VISION] Downloading bundle {bundle_hf_path} from {hf_repo}...", flush=True)
    bundle_zip = _retry_call(
        lambda: hf_hub_download(
            repo_id=hf_repo,
            filename=bundle_hf_path,
            repo_type="model",
            token=hf_token,
        ),
        label="hf_hub_download",
        max_attempts=3,
    )
    _safe_extract_zip(bundle_zip, work_dir)

    cmd = [sys.executable if entrypoint[0] in ("python", "python3") else str(entrypoint[0])] + [
        str(a) for a in entrypoint[1:]
    ]
    env = _sanitize_child_env(os.environ, config.get("env"), output_dir=output_dir)

    effective_stage = (stage if stage is not None else str(config.get("stage") or "train")).strip().lower()
    if effective_stage == "eval":
        zero_step_timeout_sec = 0
    else:
        raw_zero_timeout = str(env.get("ZERO_STEP_TIMEOUT_SEC", "300")).strip()
        try:
            zero_step_timeout_sec = int(raw_zero_timeout) if raw_zero_timeout else 0
        except ValueError:
            zero_step_timeout_sec = 300
    if env.get("AI_HUB_ALLOW_SLOW_INIT") == "1":
        zero_step_timeout_sec = 0

    raw_idle_timeout = str(env.get("IDLE_OUTPUT_TIMEOUT_SEC", "0")).strip()
    try:
        idle_timeout_sec = int(raw_idle_timeout) if raw_idle_timeout else 0
    except ValueError:
        idle_timeout_sec = 0

    elapsed_prep = time.monotonic() - stage_start_ts
    remaining_wall = max(30, int(max_wall_seconds - elapsed_prep))

    log_path = output_dir / "run.log"
    print(
        f"[AI-HUB VISION] Executing: {' '.join(cmd)} "
        f"(cwd={work_dir}, max_wall={remaining_wall}s, zero_step_timeout={zero_step_timeout_sec}s, idle_timeout={idle_timeout_sec}s)",
        flush=True,
    )
    rc = -1
    upload_exc: Exception | None = None
    try:
        rc = _run_subprocess_monitored(
            cmd=cmd,
            cwd=work_dir,
            env=env,
            log_path=log_path,
            max_wall_seconds=remaining_wall,
            zero_step_timeout_sec=zero_step_timeout_sec,
            idle_timeout_sec=idle_timeout_sec,
            should_stop=should_stop,
        )
    finally:
        if cache_commit_fn is not None:
            try:
                cache_commit_fn()
            except Exception as commit_exc:
                print(f"[AI-HUB VISION] cache_commit warning: {commit_exc}", flush=True)
        try:
            if output_dir.exists() and any(output_dir.iterdir()):
                print(f"[AI-HUB VISION] Uploading artifacts to {hf_repo}/runs/{job_tag}...", flush=True)
                _retry_call(
                    lambda: HfApi(token=hf_token).upload_folder(
                        folder_path=str(output_dir),
                        path_in_repo=f"runs/{job_tag}",
                        repo_id=hf_repo,
                        repo_type="model",
                        commit_message=f"vision artifacts {job_tag} (rc={rc})",
                    ),
                    label="upload_folder",
                    max_attempts=3,
                )
        except Exception as up_exc:
            upload_exc = up_exc
            print(f"[AI-HUB VISION] ERROR: Artifact upload failed for {hf_repo}/runs/{job_tag}: {up_exc}", file=sys.stderr, flush=True)

    if rc != 0:
        raise RuntimeError(f"Vision job {job_tag} failed with exit code {rc}")
    if upload_exc is not None:
        raise RuntimeError(f"Artifact upload failed for {hf_repo}/runs/{job_tag}: {upload_exc}") from upload_exc

    metric_file = config.get("metric_file")
    metric_key = config.get("metric_key")
    score: float | None = None
    if metric_file and metric_key:
        metric_path = (work_dir / str(metric_file)).resolve()
        if not metric_path.is_relative_to(work_dir.resolve()):
            raise ValueError(f"metric_file escapes work_dir: {metric_file!r}")
        score = _extract_metric(metric_path, str(metric_key))
        if score is None:
            print(f"[AI-HUB VISION] Warning: metric {metric_key!r} not found in {metric_file!r}", flush=True)
        else:
            print(f"[AI-HUB VISION] Extracted {metric_key} = {score}", flush=True)
    return score


def run_vision_worker(
    backend: str,
    max_wall_seconds: int = 42000,
    job_id: str | None = None,
    cache_commit_fn: Callable[[], None] | None = None,
) -> None:
    worker_id = f"{backend}-vis-{socket.gethostname()}"
    def _make_stage_fn(stage_name: str):
        def stage_fn(cfg: dict[str, Any], should_stop: Callable[[], bool] | None = None) -> float | None:
            return _run_vision_stage(
                cfg,
                stage=stage_name,
                max_wall_seconds=max_wall_seconds,
                should_stop=should_stop,
                cache_commit_fn=cache_commit_fn,
            )
        return stage_fn

    handlers = {
        "train": _make_stage_fn("train"),
        "eval": _make_stage_fn("eval"),
        "proxy_search": _make_stage_fn("proxy_search"),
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
