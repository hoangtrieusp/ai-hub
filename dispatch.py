# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import base64
import ctypes
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

KAGGLE_PROFILES = {
    "kaggle_t4": {
        "dir": "kaggle_t4",
        "id": os.environ.get("KAGGLE_T4_SLUG", "your-kaggle-username/ai-hub-worker-t4"),
        "title": "ai-hub-worker-t4",
        "enable_gpu": True,
        "enable_tpu": False,
        "machine_shape": "NvidiaTeslaT4",
    },
    "kaggle_tpu": {
        "dir": "kaggle_tpu",
        "id": os.environ.get("KAGGLE_TPU_SLUG", "your-kaggle-username/ai-hub-worker-tpu"),
        "title": "ai-hub-worker-tpu",
        "enable_gpu": False,
        "enable_tpu": True,
        "machine_shape": "TpuV5E8",
    },
}

_LAST_KAGGLE_PUSH: dict[str, float] = {}
_LAST_TRIGGER_TS: dict[str, float] = {}
_LOCAL_PROCS: list[subprocess.Popen[Any]] = []
_LAST_DISPATCH_ERRORS = 0
KAGGLE_PUSH_COOLDOWN_SEC = 90.0
TRIGGER_COOLDOWN_SEC = 90.0
_CREATE_NO_WINDOW = 0x08000000
_ALWAYS_STRIP_ENV = frozenset({"AI_HUB_ADMIN_TOKEN", "ALERT_WEBHOOK_SECRET", "ALERT_WEBHOOK_URL"})
_VALID_MODAL_BACKENDS = frozenset({"modal_l4", "modal_a100"})
_VALID_MODAL_ENGINES = frozenset({"", "qlora", "llm", "vision"})


def set_windows_keep_awake(enable: bool) -> None:
    if os.name == "nt":
        try:
            ES_CONTINUOUS = 0x80000000
            ES_SYSTEM_REQUIRED = 0x00000001
            flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
            k32 = ctypes.windll.kernel32
            k32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
            k32.SetThreadExecutionState.restype = ctypes.c_uint32
            k32.SetThreadExecutionState(flags)
        except Exception:
            pass


def _cli_subprocess_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": _CREATE_NO_WINDOW}
    return {}


def _reap_local_procs() -> None:
    alive: list[subprocess.Popen[Any]] = []
    for proc in _LOCAL_PROCS:
        try:
            if proc.poll() is None:
                alive.append(proc)
        except Exception:
            pass
    _LOCAL_PROCS[:] = alive


def _hub_get(hub_url: str, token: str, path: str) -> bytes:
    parsed = urllib.parse.urlparse(hub_url)
    if not parsed.hostname:
        raise ValueError("AI_HUB_URL must include a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("AI_HUB_URL must not contain embedded credentials")
    if not (parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"))):
        raise ValueError("AI_HUB_URL must use https://")
    req = urllib.request.Request(
        f"{hub_url.rstrip('/')}{path}",
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "AI-Hub-Dispatcher/2.0",
        },
        method="GET",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if attempt == 0 and exc.code in (502, 503, 504):
                time.sleep(1.0)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 0:
                time.sleep(1.0)
                continue
            raise
    raise RuntimeError("Unreachable retry loop in _hub_get")


def get_hub_status(hub_url: str, token: str) -> dict[str, Any]:
    return json.loads(_hub_get(hub_url, token, "/status").decode("utf-8"))


def export_research_report(hub_url: str, token: str, project: str = "", fmt: str = "md") -> str:
    params = {"format": fmt}
    if project:
        params["project"] = project
    qs = urllib.parse.urlencode(params)
    return _hub_get(hub_url, token, f"/export?{qs}").decode("utf-8")


def clean_subprocess_env(strip_worker_secrets: bool = False) -> dict[str, str]:
    drop = set(_ALWAYS_STRIP_ENV)
    if strip_worker_secrets:
        drop.add("AI_HUB_WORKER_TOKEN")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    if os.name == "nt":
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
    return env


def kaggle_kernel_is_idle(slug: str) -> bool:
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_subprocess_env(strip_worker_secrets=True),
            timeout=30,
            check=False,
            **_cli_subprocess_kwargs(),
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        print(f"[DISPATCH] Error checking Kaggle kernel status for {slug}: {exc}")
        return False
    stdout = (res.stdout or "").upper()
    out = stdout + "\n" + (res.stderr or "").upper()
    if re.search(r"\bHTTP\s*404\b|\b404\s*[-:]?\s*(?:CLIENT\s+ERROR|NOT\s+FOUND)\b|KERNEL\s+.*\bNOT\s+FOUND\b", out):
        print(f"[DISPATCH] WARNING: Kaggle kernel {slug!r} returned 404 (not found); treating as idle for initial push.")
        return True
    if res.returncode != 0:
        return False
    if any(err in out for err in ("401", "403", "UNAUTHORIZED", "FORBIDDEN", "EXCEPTION", "TIMED OUT")):
        return False
    if re.search(
        r'HAS\s+STATUS\s+"(?:KERNELWORKERSTATUS\.)?(?:QUEUED|RUNNING|CANCELREQUESTED|CANCEL_REQUESTED)"'
        r'|\bKERNELWORKERSTATUS\.(?:QUEUED|RUNNING|CANCELREQUESTED|CANCEL_REQUESTED)\b',
        out,
    ):
        return False
    if re.search(
        r'HAS\s+STATUS\s+"(?:KERNELWORKERSTATUS\.)?(?:COMPLETE|ERROR|CANCEL_ACKNOWLEDGED|NEW)"'
        r'|\bKERNELWORKERSTATUS\.(?:COMPLETE|ERROR|CANCEL_ACKNOWLEDGED|NEW)\b',
        stdout,
    ):
        return True
    return bool(re.fullmatch(r"\s*(?:COMPLETE|ERROR|CANCEL_ACKNOWLEDGED|NEW)\s*", stdout))


def _split_future_imports(entry_code: str) -> tuple[list[str], list[str]]:
    lines = entry_code.splitlines(keepends=True)
    future_lines: list[str] = []
    body_lines: list[str] = []
    in_header = True
    in_docstring = False
    doc_delim = ""

    for ln in lines:
        if not in_header:
            body_lines.append(ln)
            continue
        stripped = ln.strip()
        if in_docstring:
            body_lines.append(ln)
            if doc_delim in stripped:
                in_docstring = False
            continue
        if not stripped or stripped.startswith("#"):
            body_lines.append(ln)
            continue
        if stripped.startswith("from __future__ import "):
            future_lines.append(ln)
            continue
        if not any(b.strip() and not b.strip().startswith("#") for b in body_lines) and (
            stripped.startswith('"""') or stripped.startswith("'''")
        ):
            doc_delim = stripped[:3]
            body_lines.append(ln)
            if stripped.count(doc_delim) < 2:
                in_docstring = True
            continue
        in_header = False
        body_lines.append(ln)

    return future_lines, body_lines


def _build_kaggle_bundle(kdir: Path, entry_script: Path, deps: list[tuple[Path, str]]) -> str:
    if not entry_script.exists():
        raise FileNotFoundError(f"Missing Kaggle entry script: {entry_script}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in deps:
            if not src.exists():
                raise FileNotFoundError(f"Missing Kaggle bundle dependency: {src}")
            zf.write(src, arcname=arcname)
        zf.writestr("engines/__init__.py", "")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    entry_code = entry_script.read_text(encoding="utf-8")
    bundle_name = "bundled_run.py"
    bootstrap = (
        "import base64, io, sys, zipfile\n"
        "from pathlib import Path\n"
        "_BUNDLE_DIR = Path('/tmp/ai_hub_kaggle_bundle')\n"
        "_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)\n"
        "for _stale_py in _BUNDLE_DIR.rglob('*.py'):\n"
        "    _stale_py.unlink(missing_ok=True)\n"
        f"with zipfile.ZipFile(io.BytesIO(base64.b64decode({b64!r}))) as _zf:\n"
        "    _zf.extractall(_BUNDLE_DIR)\n"
        "if str(_BUNDLE_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(_BUNDLE_DIR))\n\n"
    )
    future_lines, body_lines = _split_future_imports(entry_code)
    bundled_src = "".join(future_lines) + bootstrap + "".join(body_lines)
    compile(bundled_src, bundle_name, "exec")
    (kdir / bundle_name).write_text(bundled_src, encoding="utf-8")
    return bundle_name


def trigger_kaggle(backend: str) -> bool:
    prof = KAGGLE_PROFILES[backend]
    slug = str(prof.get("id") or "").strip()
    if not slug or slug.startswith("your-kaggle-username/"):
        print(f"[DISPATCH] Skip {backend}: placeholder or missing Kaggle slug ({slug!r}).")
        return False
    last_push = _LAST_KAGGLE_PUSH.get(backend)
    if last_push is not None and (time.monotonic() - last_push) < KAGGLE_PUSH_COOLDOWN_SEC:
        print(f"[DISPATCH] Skip {backend}: within push cooldown window.")
        return False
    if not kaggle_kernel_is_idle(prof["id"]):
        print(f"[DISPATCH] Skip {backend}: kernel {prof['id']} busy or status check failed.")
        return False
    repo_root = Path(__file__).resolve().parent
    kdir = repo_root / prof["dir"]
    kdir.mkdir(parents=True, exist_ok=True)
    deps: list[tuple[Path, str]] = [(repo_root / "worker_wrapper.py", "worker_wrapper.py")]
    if backend == "kaggle_t4":
        deps.append((repo_root / "engines/train_unsloth.py", "engines/train_unsloth.py"))
    code_file = _build_kaggle_bundle(kdir, kdir / "run.py", deps)
    meta = {
        "id": prof["id"],
        "title": prof["title"],
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": prof["enable_gpu"],
        "enable_tpu": prof["enable_tpu"],
        "enable_internet": True,
        "machine_shape": prof["machine_shape"],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DISPATCH] Pushing {prof['id']} ({prof['machine_shape']})...")
    subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(kdir)],
        env=clean_subprocess_env(strip_worker_secrets=True),
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=120,
        **_cli_subprocess_kwargs(),
    )
    _LAST_KAGGLE_PUSH[backend] = time.monotonic()
    return True


def trigger_modal(backend: str, engine: str = "llm") -> bool:
    if backend not in _VALID_MODAL_BACKENDS:
        raise ValueError(f"Unknown Modal backend: {backend!r} (expected one of {sorted(_VALID_MODAL_BACKENDS)})")
    norm_engine = (engine or "").strip().lower()
    if norm_engine not in _VALID_MODAL_ENGINES:
        raise ValueError(f"Unknown Modal engine: {engine!r} (expected one of {sorted(_VALID_MODAL_ENGINES)})")
    last_ts = _LAST_TRIGGER_TS.get(backend)
    if last_ts is not None and (time.monotonic() - last_ts) < TRIGGER_COOLDOWN_SEC:
        print(f"[DISPATCH] Skip {backend}: within launch cooldown window.")
        return False
    fn = "run_a100" if backend == "modal_a100" else "run_l4"
    script = "modal_vision.py" if norm_engine == "vision" else "modal_worker.py"
    print(f"[DISPATCH] Launching Modal detached worker {script}::{fn}...")
    subprocess.run(
        ["modal", "run", "--detach", f"{script}::{fn}"],
        cwd=REPO_ROOT,
        env=clean_subprocess_env(strip_worker_secrets=True),
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=120,
        **_cli_subprocess_kwargs(),
    )
    _LAST_TRIGGER_TS[backend] = time.monotonic()
    return True


def trigger_gh_actions(job_id: str, stage: str, input_jsonl: str = "") -> bool:
    cd_key = f"gh_actions:{job_id}"
    last_ts = _LAST_TRIGGER_TS.get(cd_key)
    if last_ts is not None and (time.monotonic() - last_ts) < TRIGGER_COOLDOWN_SEC:
        print(f"[DISPATCH] Skip gh_actions {job_id}: within launch cooldown window.")
        return False
    repo = os.environ.get("GH_REPO", "").strip()
    if not repo or repo == "your-gh-user/ai-hub" or not re.match(r"^[\w.-]+/[\w.-]+$", repo):
        raise ValueError("GH_REPO environment variable must be set to owner/repo")
    cmd = [
        "gh", "workflow", "run", "data_eval_factory.yml",
        "--repo", repo,
        "-f", f"job_id={job_id}",
        "-f", f"stage={stage}",
    ]
    if input_jsonl:
        cmd.extend(["-f", f"input_jsonl={input_jsonl}"])
    print(f"[DISPATCH] Triggering GitHub Actions for {job_id} ({stage})...")
    subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=clean_subprocess_env(strip_worker_secrets=True),
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=True,
        **_cli_subprocess_kwargs(),
    )
    _LAST_TRIGGER_TS[cd_key] = time.monotonic()
    return True


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        handle = k32.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        code = wintypes.DWORD()
        ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
        k32.CloseHandle(handle)
        return bool(ok and code.value == 259)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def trigger_local_4060(job_id: str | None = None) -> bool:
    _reap_local_procs()
    lock_file = REPO_ROOT / ".local_4060.pid"
    if lock_file.exists():
        can_unlink = False
        try:
            raw_pid = lock_file.read_text(encoding="utf-8").strip()
            if not raw_pid:
                age = time.time() - lock_file.stat().st_mtime
                if age < 5.0:
                    print("[DISPATCH] Local GPU lock being initialized.")
                    return False
                can_unlink = True
            else:
                try:
                    pid = int(raw_pid)
                except ValueError:
                    print(f"[DISPATCH] Invalid local GPU lock contents {raw_pid!r}; leaving lock intact.")
                    return False
                if _pid_alive(pid):
                    print(f"[DISPATCH] Local GPU already busy (PID {pid}).")
                    return False
                can_unlink = True
        except (PermissionError, OSError, UnicodeDecodeError) as exc:
            print(f"[DISPATCH] Transient/permission error reading local GPU lock: {exc}; refusing to unlink.")
            return False
        if can_unlink:
            try:
                lock_file.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[DISPATCH] Could not remove stale local GPU lock: {exc}")
                return False
    try:
        fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("[DISPATCH] Local GPU lock already held.")
        return False
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"local_gpu_{time.strftime('%Y%m%d_%H%M%S')}.log"
    cmd = [sys.executable, str(REPO_ROOT / "train_local.py")]
    if job_id:
        cmd.extend(["--job-id", job_id])
    print(f"[DISPATCH] Starting local GPU (8GB+ VRAM) worker subprocess (log: {log_path})...")
    popen_kwargs: dict[str, Any] = {
        "cwd": REPO_ROOT,
        "env": clean_subprocess_env(strip_worker_secrets=False),
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        popen_kwargs["creationflags"] = _CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    proc: subprocess.Popen[Any] | None = None
    tmp_lock = lock_file.with_name(f".local_4060.pid.tmp.{os.getpid()}")
    try:
        os.close(fd)
        fd = -1
        with log_path.open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, **popen_kwargs)
        _LOCAL_PROCS.append(proc)
        tmp_lock.write_text(str(proc.pid), encoding="utf-8")
        os.replace(tmp_lock, lock_file)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            if proc in _LOCAL_PROCS:
                _LOCAL_PROCS.remove(proc)
        tmp_lock.unlink(missing_ok=True)
        lock_file.unlink(missing_ok=True)
        raise
    return True


def _parse_job_config(job: dict[str, Any]) -> dict[str, Any]:
    raw = job.get("config_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _resolve_gate_eval_score(job: dict[str, Any], cfg: dict[str, Any]) -> float | None:
    for cand in (job.get("eval_score"), job.get("parent_eval_score"), cfg.get("winner_eval_score")):
        if cand is not None:
            try:
                return float(cand)
            except (TypeError, ValueError):
                continue
    return None


def dispatch_once(hub_url: str, admin_token: str, cloud_only: bool = False, min_eval_score: float | None = None) -> None:
    global _LAST_DISPATCH_ERRORS
    _LAST_DISPATCH_ERRORS = 0
    _reap_local_procs()
    state = get_hub_status(hub_url, admin_token)
    quotas = {q["backend"]: dict(q) for q in state.get("quotas", [])}
    runnable = [j for j in state.get("runnable", []) if j["status"] in ("queued", "preempted")]
    if not runnable:
        print("[DISPATCH] Queue empty.")
        return

    pushed_kaggle: set[str] = set()
    dispatch_errors = 0
    for job in runnable:
        cfg = _parse_job_config(job)
        if min_eval_score is not None and job.get("stage") == "train":
            ev = _resolve_gate_eval_score(job, cfg)
            if ev is None or ev < min_eval_score:
                print(f"[DISPATCH] Skip {job['job_id']}: gate eval_score {ev} < {min_eval_score}.")
                continue

        def _has_quota(be: str) -> tuple[bool, str]:
            qb = quotas.get(be, {})
            raw_mc = qb.get("max_concurrent")
            if raw_mc is None:
                mc = 1
            else:
                try:
                    mc = int(raw_mc)
                except (TypeError, ValueError):
                    return False, "invalid max_concurrent"
            if mc <= 0 or (qb.get("active_sessions") or 0) >= mc:
                return False, "at concurrency cap"
            if qb.get("weekly_limit_sec") is not None and (qb.get("used_sec") or 0) >= qb["weekly_limit_sec"] - 600:
                return False, "hit weekly time cap"
            if qb.get("monthly_limit_sec") is not None and (qb.get("used_sec") or 0) >= qb["monthly_limit_sec"] - 300:
                return False, "hit monthly time cap"
            if qb.get("monthly_limit_cents") is not None:
                pool = qb.get("budget_pool")
                if pool:
                    pool_cents = sum((v.get("used_cents") or 0) for v in quotas.values() if v.get("budget_pool") == pool)
                else:
                    pool_cents = qb.get("used_cents") or 0
                if pool_cents >= qb["monthly_limit_cents"]:
                    return False, "hit monthly budget cap"
            return True, ""

        target_backend = job["target_backend"]
        fb = job.get("fallback_backend")
        fb_allowed = (
            job.get("status") == "preempted"
            and bool(fb)
            and fb != target_backend
            and not (cloud_only and fb == "local_4060")
        )

        candidates: list[str] = []
        if not (cloud_only and target_backend == "local_4060"):
            candidates.append(target_backend)
        if fb_allowed:
            candidates.append(fb)

        if not candidates:
            print(f"[DISPATCH] Skip {job['job_id']}: {target_backend} skipped in --cloud-only mode.")
            continue

        attempted = False
        for backend in candidates:
            if backend == "kaggle_tpu" and str(cfg.get("model_id") or "").strip() != "smoke-test":
                print(
                    f"[DISPATCH] WARNING: Skip {job['job_id']} on kaggle_tpu: "
                    f"model_id {cfg.get('model_id')!r} is unsupported (smoke-test only)."
                )
                continue
            if backend in pushed_kaggle:
                print(f"[DISPATCH] Skip {job['job_id']} on {backend}: already pushed in this tick.")
                if backend == target_backend:
                    break
                continue
            if backend in ("kaggle_t4", "kaggle_tpu"):
                last_push = _LAST_KAGGLE_PUSH.get(backend)
                if last_push is not None and (time.monotonic() - last_push) < KAGGLE_PUSH_COOLDOWN_SEC:
                    print(f"[DISPATCH] Skip {job['job_id']} on {backend}: within push cooldown window.")
                    if backend == target_backend:
                        break
                    continue
            elif backend in ("modal_l4", "modal_a100"):
                last_ts = _LAST_TRIGGER_TS.get(backend)
                if last_ts is not None and (time.monotonic() - last_ts) < TRIGGER_COOLDOWN_SEC:
                    print(f"[DISPATCH] Skip {job['job_id']} on {backend}: within launch cooldown window.")
                    if backend == target_backend:
                        break
                    continue
            elif backend == "gh_actions":
                last_ts = _LAST_TRIGGER_TS.get(f"gh_actions:{job['job_id']}")
                if last_ts is not None and (time.monotonic() - last_ts) < TRIGGER_COOLDOWN_SEC:
                    print(f"[DISPATCH] Skip {job['job_id']} on {backend}: within launch cooldown window.")
                    if backend == target_backend:
                        break
                    continue
            q = quotas.setdefault(backend, {"active_sessions": 0, "max_concurrent": 1})
            ok_q, reason_q = _has_quota(backend)
            if not ok_q:
                print(f"[DISPATCH] Skip {job['job_id']} on {backend}: {reason_q}.")
                continue

            attempted = True
            dispatched = False
            try:
                if backend in ("kaggle_t4", "kaggle_tpu"):
                    dispatched = trigger_kaggle(backend)
                    if dispatched:
                        pushed_kaggle.add(backend)
                elif backend in ("modal_l4", "modal_a100"):
                    dispatched = trigger_modal(backend, engine=str(cfg.get("engine") or "llm"))
                elif backend == "gh_actions":
                    input_jsonl = str(cfg.get("input_jsonl") or cfg.get("dataset_path") or "").strip()
                    dispatched = trigger_gh_actions(job["job_id"], job["stage"], input_jsonl=input_jsonl)
                elif backend == "local_4060":
                    dispatched = trigger_local_4060(job["job_id"])
                else:
                    print(f"[DISPATCH] Skip {job['job_id']}: unsupported backend {backend}.")
                    continue
            except Exception as exc:
                dispatch_errors += 1
                print(f"[DISPATCH] Failed {job['job_id']} on {backend}: {exc}")
                continue

            if dispatched:
                q["active_sessions"] = (q.get("active_sessions") or 0) + 1
                break

        if not attempted:
            continue

    _LAST_DISPATCH_ERRORS = dispatch_errors
    if dispatch_errors > 0:
        print(f"[DISPATCH] Summary: {dispatch_errors} dispatch error(s) encountered.")


def filter_jobs_by_mode(jobs: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "all":
        return jobs
    out = []
    for j in jobs:
        proj = str(j.get("project") or "").lower()
        st = str(j.get("stage") or "").lower()
        if mode == "eval":
            if st == "eval" or proj.startswith("eval"):
                out.append(j)
        elif mode == "research":
            if st == "proxy_search" or (proj.startswith(("nckh", "research")) and st != "eval"):
                out.append(j)
        elif mode == "train":
            if st in ("train", "merge") and not proj.startswith(("nckh", "research", "eval")):
                out.append(j)
            elif proj.startswith("prod") and st not in ("eval", "proxy_search"):
                out.append(j)
    return out


def watch_loop(hub_url: str, admin_token: str, interval: int = 10, mode: str = "all") -> None:
    while True:
        try:
            state = get_hub_status(hub_url, admin_token)
            print("\033[2J\033[H", end="", flush=True)
            print(f"=== AI-HUB LIVE STATUS [MODE: {mode.upper()}] ({time.strftime('%H:%M:%S')}) ===")
            print("\n[QUOTAS]")
            for q in state.get("quotas", []):
                print(
                    f"  {q.get('backend',''):11s} | active={q.get('active_sessions', 0)}/{q.get('max_concurrent', '?')} "
                    f"| sec={q.get('used_sec', 0)} | cents={q.get('used_cents', 0)}"
                )
            jobs = filter_jobs_by_mode(state.get("recent_jobs", []), mode)
            print(f"\n[JOBS - {mode.upper()} ({len(jobs)})]")
            for j in jobs[:12]:
                print(
                    f"  {j.get('job_id',''):20s} | {j.get('project',''):14s} | {j.get('stage',''):12s} | {j.get('status',''):9s} | "
                    f"{j.get('target_backend',''):10s} | step={j.get('current_step', 0)}/{j.get('max_steps', 0)} "
                    f"| loss={j.get('best_val_loss')} | eval={j.get('eval_score')}"
                )
        except Exception as exc:
            print(f"[WATCH] Transient error: {exc}")
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--loop", type=int, default=0, help="Poll interval in seconds (0 = run once)")
    parser.add_argument("--watch", action="store_true", help="Live dashboard view")
    parser.add_argument("--cloud-only", action="store_true", help="Skip local_4060 (for GitHub Actions cloud cron)")
    parser.add_argument("--mode", choices=["all", "research", "eval", "train"], default="all", help="Filter watch view by research / eval / train")
    parser.add_argument("--min-eval-score", type=float, default=None, help="Gate train jobs below this eval_score")
    parser.add_argument("--export", nargs="?", const="", default=None, help="Export non-smoke jobs for a project (optional project name)")
    parser.add_argument("--format", choices=["md", "csv", "json", "tex"], default="md", help="Export format")
    args = parser.parse_args()

    if args.loop < 0:
        parser.error("--loop must be >= 0")

    hub_url = os.environ.get("AI_HUB_URL", "").strip()
    admin_token = os.environ.get("AI_HUB_ADMIN_TOKEN", "").strip()
    if not hub_url or not admin_token:
        missing = [name for name, val in (("AI_HUB_URL", hub_url), ("AI_HUB_ADMIN_TOKEN", admin_token)) if not val]
        raise RuntimeError(f"Missing required environment variable(s): {', '.join(missing)}")

    if args.export is not None:
        print(export_research_report(hub_url, admin_token, project=args.export, fmt=args.format))
        return

    if args.watch:
        watch_loop(hub_url, admin_token, mode=args.mode)
        return

    if args.loop > 0:
        set_windows_keep_awake(True)
        try:
            while True:
                try:
                    dispatch_once(hub_url, admin_token, cloud_only=args.cloud_only, min_eval_score=args.min_eval_score)
                except Exception as exc:
                    print(f"[DISPATCH] Error: {exc}")
                time.sleep(args.loop)
        finally:
            set_windows_keep_awake(False)
    else:
        dispatch_once(hub_url, admin_token, cloud_only=args.cloud_only, min_eval_score=args.min_eval_score)
        if _LAST_DISPATCH_ERRORS > 0:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
