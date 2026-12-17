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
import shutil
import subprocess
import sys
import time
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
KAGGLE_PUSH_COOLDOWN_SEC = 90.0
TRIGGER_COOLDOWN_SEC = 90.0


def set_windows_keep_awake(enable: bool) -> None:
    if os.name == "nt":
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        k32.SetThreadExecutionState.restype = ctypes.c_uint32
        k32.SetThreadExecutionState(flags)


def _hub_get(hub_url: str, token: str, path: str) -> bytes:
    parsed = urllib.parse.urlparse(hub_url)
    if not (parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname == "127.0.0.1")):
        raise ValueError("AI_HUB_URL must use https://")
    req = urllib.request.Request(
        f"{hub_url.rstrip('/')}{path}",
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "AI-Hub-Dispatcher/2.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def get_hub_status(hub_url: str, token: str) -> dict[str, Any]:
    return json.loads(_hub_get(hub_url, token, "/status").decode("utf-8"))


def export_research_report(hub_url: str, token: str, project: str = "", fmt: str = "md") -> str:
    params = {"format": fmt}
    if project:
        params["project"] = project
    qs = urllib.parse.urlencode(params)
    return _hub_get(hub_url, token, f"/export?{qs}").decode("utf-8")


def clean_subprocess_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "AI_HUB_ADMIN_TOKEN"}


def kaggle_kernel_is_idle(slug: str) -> bool:
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=clean_subprocess_env(),
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False
    out = ((res.stdout or "") + "\n" + (res.stderr or "")).upper()
    if re.search(r"\bHTTP\s*404\b|\b404\s*[-:]?\s*(?:CLIENT\s+ERROR|NOT\s+FOUND)\b|KERNEL\s+.*\bNOT\s+FOUND\b", out):
        return True
    if res.returncode != 0:
        return False
    if any(err in out for err in ("401", "403", "UNAUTHORIZED", "FORBIDDEN", "EXCEPTION", "TIMED OUT")):
        return False
    if any(s in out for s in ("QUEUED", "RUNNING", "CANCELREQUESTED", "CANCEL_REQUESTED")):
        return False
    return bool(re.search(r"\b(?:COMPLETE|ERROR|CANCEL_ACKNOWLEDGED)\b", out))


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
        f"with zipfile.ZipFile(io.BytesIO(base64.b64decode({b64!r}))) as _zf:\n"
        "    _zf.extractall(_BUNDLE_DIR)\n"
        "if str(_BUNDLE_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(_BUNDLE_DIR))\n\n"
    )
    future_lines, body_lines = [], []
    for ln in entry_code.splitlines(keepends=True):
        if ln.startswith("from __future__ import ") and not body_lines:
            future_lines.append(ln)
        else:
            body_lines.append(ln)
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
    subprocess.run(["kaggle", "kernels", "push", "-p", str(kdir)], env=clean_subprocess_env(), check=True, timeout=120)
    _LAST_KAGGLE_PUSH[backend] = time.monotonic()
    return True


def trigger_modal(backend: str, engine: str = "llm") -> bool:
    last_ts = _LAST_TRIGGER_TS.get(backend)
    if last_ts is not None and (time.monotonic() - last_ts) < TRIGGER_COOLDOWN_SEC:
        print(f"[DISPATCH] Skip {backend}: within launch cooldown window.")
        return False
    fn = "run_a100" if backend == "modal_a100" else "run_l4"
    script = "modal_vision.py" if engine == "vision" else "modal_worker.py"
    print(f"[DISPATCH] Launching Modal detached worker {script}::{fn}...")
    subprocess.run(
        ["modal", "run", "--detach", f"{script}::{fn}"],
        cwd=REPO_ROOT,
        env=clean_subprocess_env(),
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=120,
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
    subprocess.run(cmd, cwd=REPO_ROOT, env=clean_subprocess_env(), stdin=subprocess.DEVNULL, timeout=60, check=True)
    _LAST_TRIGGER_TS[cd_key] = time.monotonic()
    return True


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        handle = k32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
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
    lock_file = REPO_ROOT / ".local_4060.pid"
    if lock_file.exists():
        try:
            pid = int(lock_file.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                print(f"[DISPATCH] Local GPU already busy (PID {pid}).")
                return False
        except Exception:
            pass
        lock_file.unlink(missing_ok=True)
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
    popen_kwargs: dict[str, Any] = {"cwd": REPO_ROOT, "env": clean_subprocess_env(), "stdin": subprocess.DEVNULL}
    if os.name == "nt":
        popen_kwargs["creationflags"] = 0x00000200
    else:
        popen_kwargs["start_new_session"] = True
    try:
        with log_path.open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, **popen_kwargs)
        os.write(fd, str(proc.pid).encode("utf-8"))
        os.close(fd)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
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
    state = get_hub_status(hub_url, admin_token)
    quotas = {q["backend"]: dict(q) for q in state.get("quotas", [])}
    runnable = [j for j in state.get("runnable", []) if j["status"] in ("queued", "preempted")]
    if not runnable:
        print("[DISPATCH] Queue empty.")
        return

    pushed_kaggle: set[str] = set()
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
            mc = 1 if raw_mc is None else int(raw_mc)
            if mc <= 0 or qb.get("active_sessions", 0) >= mc:
                return False, "at concurrency cap"
            if qb.get("weekly_limit_sec") is not None and qb.get("used_sec", 0) >= qb["weekly_limit_sec"] - 600:
                return False, "hit weekly time cap"
            if qb.get("monthly_limit_sec") is not None and qb.get("used_sec", 0) >= qb["monthly_limit_sec"] - 300:
                return False, "hit monthly time cap"
            if qb.get("monthly_limit_cents") is not None:
                pool = qb.get("budget_pool")
                pool_cents = sum(v.get("used_cents", 0) for v in quotas.values() if v.get("budget_pool") == pool) if pool else qb.get("used_cents", 0)
                if pool_cents >= qb["monthly_limit_cents"]:
                    return False, "hit monthly budget cap"
            return True, ""

        backend = job["target_backend"]
        fb = job.get("fallback_backend")
        fb_allowed = bool(fb) and not (cloud_only and fb == "local_4060")
        if fb_allowed and (job["status"] == "preempted" or (cloud_only and backend == "local_4060")):
            fb_ok, _ = _has_quota(fb)
            if fb_ok and fb not in pushed_kaggle:
                backend = fb

        if backend in pushed_kaggle:
            if fb_allowed and fb != backend and fb not in pushed_kaggle and _has_quota(fb)[0]:
                backend = fb
            else:
                print(f"[DISPATCH] Skip {job['job_id']}: {backend} already pushed in this tick.")
                continue

        q = quotas.setdefault(backend, {"active_sessions": 0, "max_concurrent": 1})
        ok_q, reason_q = _has_quota(backend)
        if not ok_q:
            if fb_allowed and fb != backend and fb not in pushed_kaggle and _has_quota(fb)[0]:
                backend = fb
                q = quotas.setdefault(backend, {"active_sessions": 0, "max_concurrent": 1})
            else:
                print(f"[DISPATCH] Skip {job['job_id']}: {backend} {reason_q}.")
                continue

        dispatched = False
        try:
            if backend in ("kaggle_t4", "kaggle_tpu"):
                dispatched = trigger_kaggle(backend)
                if dispatched:
                    pushed_kaggle.add(backend)
            elif backend in ("modal_l4", "modal_a100"):
                dispatched = trigger_modal(backend, engine=str(cfg.get("engine", "llm")))
            elif backend == "gh_actions":
                input_jsonl = str(cfg.get("input_jsonl") or cfg.get("dataset_path") or "").strip()
                dispatched = trigger_gh_actions(job["job_id"], job["stage"], input_jsonl=input_jsonl)
            elif backend == "local_4060":
                if cloud_only:
                    print(f"[DISPATCH] Skip {job['job_id']}: local_4060 skipped in --cloud-only mode.")
                    continue
                dispatched = trigger_local_4060(job["job_id"])
            else:
                print(f"[DISPATCH] Skip {job['job_id']}: unsupported backend {backend}.")
        except Exception as exc:
            print(f"[DISPATCH] Failed {job['job_id']} on {backend}: {exc}")
            continue

        if dispatched:
            q["active_sessions"] = q.get("active_sessions", 0) + 1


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
                print(f"  {q['backend']:11s} | active={q['active_sessions']}/{q['max_concurrent']} | sec={q['used_sec']} | cents={q['used_cents']}")
            jobs = filter_jobs_by_mode(state.get("recent_jobs", []), mode)
            print(f"\n[JOBS - {mode.upper()} ({len(jobs)})]")
            for j in jobs[:12]:
                print(
                    f"  {j['job_id']:20s} | {j.get('project',''):14s} | {j['stage']:12s} | {j['status']:9s} | "
                    f"{j['target_backend']:10s} | step={j['current_step']}/{j['max_steps']} | loss={j['best_val_loss']} | eval={j.get('eval_score')}"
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


if __name__ == "__main__":
    main()
