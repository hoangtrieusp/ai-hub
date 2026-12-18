# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

try:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
except ImportError:
    HfApi = None  # type: ignore[assignment]
    hf_hub_download = None  # type: ignore[assignment]
    snapshot_download = None  # type: ignore[assignment]

import worker_wrapper
from worker_wrapper import run_resilient_job

_PreemptBase = getattr(worker_wrapper, "PreemptRequestedError", None)
if _PreemptBase is not None and isinstance(_PreemptBase, type) and issubclass(_PreemptBase, BaseException):
    PreemptRequestedError = _PreemptBase
else:
    class PreemptRequestedError(TimeoutError):  # type: ignore[no-redef]
        is_preempt: bool = True


def _report_stage_step(step: int) -> None:
    fn = getattr(worker_wrapper, "report_stage_step", None)
    if callable(fn):
        try:
            fn(step)
        except Exception:
            pass


_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_PROGRESS_KW = r"(?:of|loss|lr|grad|val|eval|train|acc|dice|mem|tok|sec|ms|it/s|s/it|done|batch|step|epoch|iter(?:ation)?)\b"
_STEP_RE = re.compile(
    r"(?<![\w\-./])(step|epoch|iter(?:ation)?|batch)"
    r"(?:"
    r"[ \t]*=[ \t]*(\d+)"
    r"|[ \t]*\[[ \t]*(\d+)(?:[ \t]*/[ \t]*\d+)?[ \t]*\]"
    r"|(?:[ \t]*:[ \t]*|[ \t]+)(\d+)(?:[ \t]*/[ \t]*\d+|[ \t]*,|[ \t]*$|(?:[ \t]*[:;|\-][ \t]*|[ \t]+)"
    + _PROGRESS_KW
    + r")"
    r")",
    re.IGNORECASE,
)
_CONFIG_LINE_RE = re.compile(
    r"\b(?:config|args|hparams|namespace|hyperparam(?:eter)?s?|argparse|cli_args)\b",
    re.IGNORECASE,
)
_PROGRESS_CONTEXT_RE = re.compile(r"\b(?:loss|lr|grad|acc|dice|it/s|s/it|done|step|epoch|iter(?:ation)?)\b|/\d+", re.IGNORECASE)

_STRIP_ENV_KEYS = {
    "AI_HUB_ADMIN_TOKEN",
    "AI_HUB_WORKER_TOKEN",
    "HF_TOKEN",
    "CLOUDFLARE_API_TOKEN",
    "WANDB_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
}
_BLOCKED_OVERRIDE_KEYS = {
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "PYTHONPATH",
    "PATH",
    "AI_HUB_URL",
    "AI_HUB_WORKER_TOKEN",
    "AI_HUB_ADMIN_TOKEN",
    "HF_TOKEN",
    "AI_HUB_ALLOW_SLOW_INIT",
    "ZERO_STEP_TIMEOUT_SEC",
    "IDLE_OUTPUT_TIMEOUT_SEC",
    "AI_HUB_OUTPUT_DIR",
    "AI_HUB_CACHE_DIR",
    "HF_HOME",
    "TORCH_HOME",
    "HF_CKPT_REPO",
    "CUDA_VISIBLE_DEVICES",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PYTHONUSERBASE",
    "PYTHONBREAKPOINT",
    "BASH_ENV",
    "ENV",
}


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


def _normalize_posix_rel_path(raw: str, label: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string")
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or any(ord(c) < 32 for c in cleaned):
        raise ValueError(f"Invalid {label}: {raw!r}")
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(f"{label} must be a relative path: {raw!r}")
    parts = PurePosixPath(cleaned).parts
    if not parts or ".." in parts:
        raise ValueError(f"Unsafe {label}: {raw!r}")
    return cleaned


def _reject_symlinks_in_dir(root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"Refusing symlink directory: {root}")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        if os.path.islink(dirpath):
            raise ValueError(f"Refusing symlink in output_dir: {dirpath}")
        for name in dirnames:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                raise ValueError(f"Refusing symlink directory in output_dir: {full}")
        for name in filenames:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                raise ValueError(f"Refusing symlink file in output_dir: {full}")


def _safe_extract_zip(
    zip_path: str | Path,
    dest_dir: Path,
    max_bytes: int = 2 * 1024**3,
    max_entries: int = 50_000,
) -> None:
    dest_root = dest_dir.resolve()
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    header_total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"Bundle exceeds max entry count ({len(infos)} > {max_entries})")
        for info in infos:
            if "\\" in info.filename:
                raise ValueError(f"Unsafe backslash in bundle path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Refusing symlink in bundle: {info.filename}")
            target = (dest_root / info.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path in bundle: {info.filename}")
            if not info.is_dir() and target == dest_root:
                raise ValueError(f"Unsafe path in bundle: {info.filename}")
            header_total += info.file_size
            if header_total > max_bytes:
                raise ValueError("Bundle exceeds max uncompressed size")

        if header_total > 0:
            free_bytes = shutil.disk_usage(dest_root.parent).free
            headroom = 16 * 1024 * 1024
            if free_bytes < header_total + headroom:
                raise OSError(
                    f"Insufficient disk space to extract bundle: need ~{header_total + headroom} bytes, "
                    f"have {free_bytes} bytes"
                )

        staging_dir = Path(tempfile.mkdtemp(dir=dest_root.parent, prefix=f".{dest_root.name}.", suffix=".tmp")).resolve()
        try:
            written_total = 0
            for info in infos:
                target = (staging_dir / info.filename).resolve()
                if not target.is_relative_to(staging_dir):
                    raise ValueError(f"Unsafe path in bundle: {info.filename}")
                if info.is_dir():
                    if target.exists() and not target.is_dir():
                        raise ValueError(f"Archive path collision (file vs dir): {info.filename}")
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if target == staging_dir:
                    raise ValueError(f"Unsafe path in bundle: {info.filename}")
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
                                raise ValueError("Bundle exceeds max uncompressed size")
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


def _extract_metric(report_path: Path, metric_key: str) -> float | None:
    if not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and metric_key in data:
        cur: Any = data[metric_key]
    else:
        cur = data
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


def _sanitize_child_env(
    base_env: dict[str, str],
    overrides: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> dict[str, str]:
    env = {k: v for k, v in base_env.items() if k.upper() not in _STRIP_ENV_KEYS}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    if output_dir is not None:
        env["AI_HUB_OUTPUT_DIR"] = str(output_dir)
    env.setdefault("AI_HUB_CACHE_DIR", "/cache")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("config.env must be a dict")
    for k, v in (overrides or {}).items():
        key = str(k)
        if key.upper() in _BLOCKED_OVERRIDE_KEYS:
            print(f"[AI-HUB VISION] Ignoring blocked env override: {key}", flush=True)
            continue
        env[key] = str(v)
    return env


def _terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 10.0, *, force_pg: bool = False) -> None:
    exited = proc.poll() is not None
    if exited and not (force_pg and os.name == "posix"):
        return

    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        return

    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        return
    if not exited:
        deadline = time.monotonic() + max(0.5, grace_s)
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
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
            is_transient_val_err = isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
            if (isinstance(exc, ValueError) and not is_transient_val_err) or status in (401, 403, 404):
                raise
            if attempt < max_attempts:
                delay = min(30.0, base_delay * (2 ** (attempt - 1)))
                print(
                    f"[AI-HUB VISION] {label} failed (attempt {attempt}/{max_attempts}): {exc}; retrying in {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _parse_step_from_line(line: str) -> int | None:
    stripped = _ANSI_CSI_RE.sub("", line)
    clean = (stripped[:512] + "\x00") if len(stripped) > 512 else stripped
    if _CONFIG_LINE_RE.search(clean):
        return None
    best_prio = -1
    best_val: int | None = None
    has_progress_ctx = bool(_PROGRESS_CONTEXT_RE.search(clean))
    for m in _STEP_RE.finditer(clean):
        kw = (m.group(1) or "").lower()
        raw = m.group(2) or m.group(3) or m.group(4)
        if raw is None:
            continue
        if kw == "batch" and m.group(2) is not None and not has_progress_ctx:
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        if val <= 0:
            continue
        if kw in ("step", "iter", "iteration"):
            prio = 3
        elif kw == "batch":
            prio = 2
        else:
            prio = 1
        if prio > best_prio or (prio == best_prio and best_val is not None and val > best_val):
            best_prio = prio
            best_val = val
    return best_val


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
    out_q: queue.Queue[str | None] = queue.Queue(maxsize=4096)
    stop_reader = threading.Event()
    max_lines_per_tick = 256
    max_drain_sec_per_tick = 0.25

    def _enqueue_bounded(item: str | None) -> None:
        while not stop_reader.is_set():
            try:
                out_q.put_nowait(item)
                return
            except queue.Full:
                try:
                    old = out_q.get_nowait()
                    if old is None:
                        try:
                            out_q.put_nowait(None)
                        except queue.Full:
                            pass
                        return
                except queue.Empty:
                    pass

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                if stop_reader.is_set():
                    break
                _enqueue_bounded(raw_line)
        except (ValueError, OSError):
            pass
        finally:
            if not stop_reader.is_set():
                _enqueue_bounded(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    eof = False

    def _handle_line(item: str, lf: Any) -> None:
        nonlocal last_output_ts, max_seen_step, log_write_failed
        last_output_ts = time.monotonic()
        step_val = _parse_step_from_line(item)
        if step_val is not None and step_val > 0 and step_val > max_seen_step:
            max_seen_step = step_val
            _report_stage_step(max_seen_step)
        sys.stdout.write(item)
        sys.stdout.flush()
        if not log_write_failed:
            try:
                lf.write(item)
                if "\r" in item:
                    lf.flush()
            except OSError as exc:
                log_write_failed = True
                print(
                    f"[AI-HUB VISION] WARNING: log write failed ({exc}); continuing without file log",
                    file=sys.stderr,
                    flush=True,
                )

    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as lf:
            while True:
                # Drain bounded batch of queued output BEFORE evaluating watchdogs so floods cannot starve them.
                drained = 0
                drain_deadline = time.monotonic() + max_drain_sec_per_tick
                while drained < max_lines_per_tick and time.monotonic() < drain_deadline:
                    try:
                        queued = out_q.get_nowait()
                    except queue.Empty:
                        break
                    if queued is None:
                        eof = True
                        break
                    _handle_line(queued, lf)
                    drained += 1

                if eof and proc.poll() is not None:
                    break

                now = time.monotonic()
                if should_stop is not None and should_stop():
                    _terminate_process_group(proc, force_pg=True)
                    raise KeyboardInterrupt("Stop requested while vision subprocess running")
                if max_wall_seconds is not None and max_wall_seconds > 0 and (now - start_ts) >= max_wall_seconds:
                    _terminate_process_group(proc, force_pg=True)
                    exc = PreemptRequestedError(f"Vision subprocess exceeded max_wall_seconds={max_wall_seconds}")
                    setattr(exc, "is_preempt", True)
                    raise exc
                if (
                    zero_step_timeout_sec is not None
                    and zero_step_timeout_sec > 0
                    and max_seen_step <= 0
                    and (now - start_ts) >= zero_step_timeout_sec
                ):
                    _terminate_process_group(proc, force_pg=True)
                    raise TimeoutError(
                        f"Vision subprocess stayed at step 0 for {int(now - start_ts)}s "
                        f"(ZERO_STEP_TIMEOUT_SEC={zero_step_timeout_sec})"
                    )
                if (
                    idle_timeout_sec is not None
                    and idle_timeout_sec > 0
                    and (now - last_output_ts) >= idle_timeout_sec
                ):
                    _terminate_process_group(proc, force_pg=True)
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
                            _terminate_process_group(proc, grace_s=1.0, force_pg=True)
                            break
                    continue
                if item is None:
                    eof = True
                    if proc.poll() is not None:
                        break
                    continue
                _handle_line(item, lf)
        try:
            return proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc, force_pg=True)
            return proc.poll() if proc.poll() is not None else -1
    except BaseException:
        _terminate_process_group(proc, force_pg=True)
        raise
    finally:
        stop_reader.set()
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except OSError:
            pass
        reader.join(timeout=1.0)


def _best_effort_resume_download(
    hf_repo: str,
    hf_token: str,
    remote_run_path: str,
    output_dir: Path,
    work_root: Path,
) -> bool:
    if snapshot_download is None:
        print("[AI-HUB VISION] Skipping resume download: huggingface_hub.snapshot_download unavailable", flush=True)
        return False
    resume_tmp = Path(tempfile.mkdtemp(dir=work_root, prefix="_resume_")).resolve()
    try:
        print(f"[AI-HUB VISION] Attempting best-effort resume download from {hf_repo}/{remote_run_path}...", flush=True)
        _retry_call(
            lambda: snapshot_download(
                repo_id=hf_repo,
                repo_type="model",
                token=hf_token,
                allow_patterns=f"{remote_run_path}/**",
                local_dir=str(resume_tmp),
            ),
            label="resume_snapshot_download",
            max_attempts=2,
        )
        src_dir = (resume_tmp / remote_run_path).resolve()
        if not src_dir.is_relative_to(resume_tmp) or not src_dir.is_dir():
            print(f"[AI-HUB VISION] No prior resume artifacts found at {hf_repo}/{remote_run_path}", flush=True)
            return False
        _reject_symlinks_in_dir(src_dir)
        out_root = output_dir.resolve()
        restored = 0
        for item in src_dir.iterdir():
            dst_item = (out_root / item.name).resolve()
            if not dst_item.is_relative_to(out_root):
                raise ValueError(f"Unsafe resume artifact path: {item.name!r}")
            if dst_item.exists() or dst_item.is_symlink():
                if dst_item.is_dir() and not dst_item.is_symlink():
                    _rmtree_force(dst_item)
                else:
                    dst_item.unlink(missing_ok=True)
            shutil.move(str(item), str(dst_item))
            restored += 1
        print(f"[AI-HUB VISION] Restored {restored} resume artifact(s) into {output_dir}", flush=True)
        return restored > 0
    except Exception as exc:
        print(
            f"[AI-HUB VISION] Best-effort resume download from {hf_repo}/{remote_run_path} skipped/failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False
    finally:
        _rmtree_force(resume_tmp)


def _run_vision_stage(
    config: dict[str, Any],
    *,
    stage: str | None = None,
    max_wall_seconds: int = 42000,
    should_stop: Callable[[], bool] | None = None,
    cache_commit_fn: Callable[[], None] | None = None,
    cache_reload_fn: Callable[[], None] | None = None,
) -> float | None:
    if HfApi is None or hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required for vision_worker")

    if cache_reload_fn is not None:
        cache_reload_fn()

    stage_start_ts = time.monotonic()
    hf_repo = os.environ["HF_CKPT_REPO"]
    hf_token = os.environ["HF_TOKEN"]
    bundle_hf_path = _normalize_posix_rel_path(str(config["bundle_hf_path"]), "bundle_hf_path")
    job_tag = str(config.get("job_tag") or PurePosixPath(bundle_hf_path).stem)
    raw_ep = config.get("entrypoint")
    if not isinstance(raw_ep, list) or not raw_ep:
        raise ValueError("config.entrypoint must be a non-empty list")
    entrypoint: list[str] = []
    for item in raw_ep:
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            raise ValueError(f"Invalid entrypoint argument: {item!r}")
        entrypoint.append(item)

    if not _SAFE_ID_RE.match(job_tag) or job_tag in (".", "..") or ".." in job_tag:
        raise ValueError(f"Invalid job_tag: {job_tag!r}")

    raw_env_overrides = config.get("env")
    if raw_env_overrides is not None and not isinstance(raw_env_overrides, dict):
        raise ValueError("config.env must be a dict")

    output_rel = _normalize_posix_rel_path(str(config.get("output_dir", "outputs")), "output_dir")

    tmp_base_env = (os.environ.get("VISION_TMP_DIR") or "").strip()
    if tmp_base_env:
        Path(tmp_base_env).mkdir(parents=True, exist_ok=True)
        work_root = Path(tempfile.mkdtemp(prefix=f"ai_hub_vision_{job_tag}_", dir=tmp_base_env)).resolve()
    else:
        work_root = Path(tempfile.mkdtemp(prefix=f"ai_hub_vision_{job_tag}_")).resolve()

    try:
        work_dir = work_root / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir = (work_dir / output_rel).resolve()
        if not output_dir.is_relative_to(work_dir.resolve()):
            raise ValueError(f"output_dir escapes work_dir: {output_rel!r}")
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"[AI-HUB VISION] Downloading bundle {bundle_hf_path} from {hf_repo}...", flush=True)
        for dl_attempt in range(2):
            force_dl = dl_attempt > 0
            bundle_zip = _retry_call(
                lambda _force=force_dl: hf_hub_download(
                    repo_id=hf_repo,
                    filename=bundle_hf_path,
                    repo_type="model",
                    token=hf_token,
                    **({"force_download": True} if _force else {}),
                ),
                label="hf_hub_download",
                max_attempts=3,
            )
            try:
                _safe_extract_zip(bundle_zip, work_dir)
                break
            except zipfile.BadZipFile:
                try:
                    Path(bundle_zip).unlink(missing_ok=True)
                except OSError:
                    pass
                if dl_attempt == 0:
                    print(
                        f"[AI-HUB VISION] Corrupt cached zip for {bundle_hf_path}; forcing re-download...",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                raise

        cmd = [sys.executable if entrypoint[0] in ("python", "python3") else str(entrypoint[0])] + entrypoint[1:]
        env = _sanitize_child_env(os.environ, raw_env_overrides, output_dir=output_dir)

        effective_stage = (stage if stage is not None else str(config.get("stage") or "train")).strip().lower()
        if effective_stage == "eval":
            zero_step_timeout_sec = 0
        else:
            raw_zero_timeout = str(os.environ.get("ZERO_STEP_TIMEOUT_SEC", "300")).strip()
            try:
                zero_step_timeout_sec = int(raw_zero_timeout) if raw_zero_timeout else 0
            except ValueError:
                zero_step_timeout_sec = 300
        if os.environ.get("AI_HUB_ALLOW_SLOW_INIT") == "1":
            zero_step_timeout_sec = 0

        raw_idle_timeout = str(os.environ.get("IDLE_OUTPUT_TIMEOUT_SEC", "0")).strip()
        try:
            idle_timeout_sec = int(raw_idle_timeout) if raw_idle_timeout else 0
        except ValueError:
            idle_timeout_sec = 0

        elapsed_prep = time.monotonic() - stage_start_ts
        remaining_wall = max(30, int(max_wall_seconds - elapsed_prep))

        resume_dir_env = str(os.environ.get("AI_HUB_RESUME_DIR", "")).strip()
        raw_suffix = Path(resume_dir_env).name if resume_dir_env else "latest"
        run_suffix = (
            raw_suffix
            if (_SAFE_ID_RE.match(raw_suffix) and raw_suffix not in (".", "..") and ".." not in raw_suffix)
            else "latest"
        )
        if not resume_dir_env:
            os.environ["AI_HUB_RESUME_DIR"] = str(output_dir)
        remote_run_path = f"runs/{job_tag}/{run_suffix}"

        if bool(config.get("resume")) and output_dir.exists() and not any(output_dir.iterdir()):
            _best_effort_resume_download(
                hf_repo=hf_repo,
                hf_token=hf_token,
                remote_run_path=remote_run_path,
                output_dir=output_dir,
                work_root=work_root,
            )

        log_path = output_dir / "run.log"
        print(
            f"[AI-HUB VISION] Executing: {' '.join(cmd)} "
            f"(cwd={work_dir}, max_wall={remaining_wall}s, zero_step_timeout={zero_step_timeout_sec}s, idle_timeout={idle_timeout_sec}s)",
            flush=True,
        )
        rc = -1
        upload_exc: Exception | None = None
        commit_exc: Exception | None = None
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
                except Exception as c_exc:
                    commit_exc = c_exc
                    print(f"[AI-HUB VISION] cache_commit error: {c_exc}", file=sys.stderr, flush=True)
            try:
                if output_dir.exists() or output_dir.is_symlink():
                    _reject_symlinks_in_dir(output_dir)
                if output_dir.exists() and any(output_dir.iterdir()):
                    print(f"[AI-HUB VISION] Uploading artifacts to {hf_repo}/{remote_run_path}...", flush=True)
                    _retry_call(
                        lambda: HfApi(token=hf_token).upload_folder(
                            folder_path=str(output_dir),
                            path_in_repo=remote_run_path,
                            repo_id=hf_repo,
                            repo_type="model",
                            commit_message=f"vision artifacts {job_tag} ({run_suffix}, rc={rc})",
                        ),
                        label="upload_folder",
                        max_attempts=3,
                    )
            except Exception as up_exc:
                upload_exc = up_exc
                print(
                    f"[AI-HUB VISION] ERROR: Artifact upload failed for {hf_repo}/{remote_run_path}: {up_exc}",
                    file=sys.stderr,
                    flush=True,
                )

        if rc != 0:
            raise RuntimeError(f"Vision job {job_tag} failed with exit code {rc}")
        if commit_exc is not None:
            raise RuntimeError(f"Cache commit failed for {job_tag}: {commit_exc}") from commit_exc
        if upload_exc is not None:
            raise RuntimeError(f"Artifact upload failed for {hf_repo}/{remote_run_path}: {upload_exc}") from upload_exc

        metric_file = config.get("metric_file")
        metric_key = config.get("metric_key")
        score: float | None = None
        if metric_file and metric_key:
            norm_metric_file = _normalize_posix_rel_path(str(metric_file), "metric_file")
            metric_path = (work_dir / norm_metric_file).resolve()
            if not metric_path.is_relative_to(work_dir.resolve()):
                raise ValueError(f"metric_file escapes work_dir: {metric_file!r}")
            score = _extract_metric(metric_path, str(metric_key))
            if score is None:
                print(f"[AI-HUB VISION] Warning: metric {metric_key!r} not found in {metric_file!r}", flush=True)
            else:
                print(f"[AI-HUB VISION] Extracted {metric_key} = {score}", flush=True)
        return score
    finally:
        _rmtree_force(work_root)


def run_vision_worker(
    backend: str,
    max_wall_seconds: int = 42000,
    job_id: str | None = None,
    cache_commit_fn: Callable[[], None] | None = None,
    cache_reload_fn: Callable[[], None] | None = None,
) -> None:
    worker_id = f"{backend}-vis-{socket.gethostname()}"
    container_deadline = time.monotonic() + max(30, int(max_wall_seconds))

    def _make_stage_fn(stage_name: str):
        def stage_fn(cfg: dict[str, Any], should_stop: Callable[[], bool] | None = None) -> float | None:
            remaining = max(30, int(container_deadline - time.monotonic()))
            return _run_vision_stage(
                cfg,
                stage=stage_name,
                max_wall_seconds=remaining,
                should_stop=should_stop,
                cache_commit_fn=cache_commit_fn,
                cache_reload_fn=cache_reload_fn,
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
        engine="vision",
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--max-wall-seconds", type=int, default=42000)
    args = parser.parse_args()
    run_vision_worker(backend=args.backend, max_wall_seconds=args.max_wall_seconds, job_id=args.job_id)
