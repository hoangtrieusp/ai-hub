# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
import time
from pathlib import Path

_STRIP_ADMIN_ENV = ("AI_HUB_ADMIN_TOKEN", "ALERT_WEBHOOK_SECRET", "ALERT_WEBHOOK_URL")
_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def _strip_admin_secrets() -> None:
    for key in _STRIP_ADMIN_ENV:
        os.environ.pop(key, None)


try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass
_strip_admin_secrets()


def _set_windows_keep_awake(enable: bool) -> None:
    if os.name == "nt":
        try:
            es_continuous = 0x80000000
            es_system_required = 0x00000001
            flags = (es_continuous | es_system_required) if enable else es_continuous
            k32 = ctypes.windll.kernel32
            k32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
            k32.SetThreadExecutionState.restype = ctypes.c_uint32
            k32.SetThreadExecutionState(flags)
        except Exception:
            pass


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
    except PermissionError:
        return True
    except OSError:
        return False
    # P2-07: On Linux, treat zombie ('Z') or dead ('X') processes as not alive.
    proc_stat = Path(f"/proc/{pid}/stat")
    try:
        stat_text = proc_stat.read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen != -1:
            rest = stat_text[rparen + 1 :].lstrip()
            if rest and rest[0] in ("Z", "X"):
                return False
    except OSError:
        pass
    return True


def _validate_job_id(job_id: str | None) -> str | None:
    if job_id is None:
        return None
    clean = job_id.strip()
    if not clean:
        return None
    if not _JOB_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid job_id {clean!r}: must match {_JOB_ID_RE.pattern}")
    return clean


def _replace_with_retry(src: Path, dst: Path, attempts: int = 5, delay_sec: float = 0.05) -> None:
    """Retry os.replace on transient Windows PermissionError."""
    for attempt in range(max(1, attempts)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(delay_sec * (attempt + 1))


def _release_parent_handoff_lock(lock_file: Path) -> None:
    """Best-effort cleanup if this child aborts before claiming a parent-handed-off lock."""
    parent_pid = os.getppid()
    if parent_pid <= 1:
        return
    try:
        orig_stat = lock_file.stat()
        raw = lock_file.read_text(encoding="utf-8").strip()
        if raw == str(parent_pid):
            _safe_unlink_if_unchanged(lock_file, orig_stat)
    except (OSError, UnicodeDecodeError):
        pass


def _safe_unlink_if_unchanged(path: Path, orig_stat: os.stat_result) -> bool:
    """P1-11: Prevent TOCTOU unlink of a newly created lockfile."""
    try:
        cur_stat = path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if cur_stat.st_ino != orig_stat.st_ino or cur_stat.st_mtime_ns != orig_stat.st_mtime_ns:
        return False
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _acquire_lock(lock_file: Path) -> bool:
    my_pid = os.getpid()
    parent_pid = os.getppid()
    for _ in range(2):
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                orig_stat = lock_file.stat()
                raw = lock_file.read_text(encoding="utf-8").strip()
                age = time.time() - orig_stat.st_mtime
            except (OSError, UnicodeDecodeError):
                print(f"[LOCAL] Lockfile {lock_file} exists but could not be read; refusing to start.", file=sys.stderr)
                return False
            if not raw:
                # P0-04: Never blindly take over an empty lockfile while another process is initializing it.
                if age < 5.0:
                    print(f"[LOCAL] Lockfile {lock_file} is being initialized; refusing to start.", file=sys.stderr)
                    return False
                if not _safe_unlink_if_unchanged(lock_file, orig_stat):
                    return False
                continue
            try:
                existing_pid = int(raw)
            except ValueError:
                print(f"[LOCAL] Lockfile {lock_file} has invalid PID {raw!r}; refusing to start.", file=sys.stderr)
                return False
            if existing_pid == my_pid:
                return True
            if existing_pid == parent_pid:
                # P0-04 & P1-10: Handoff from parent dispatch.py — atomically claim ownership with my_pid.
                tmp_lock = lock_file.with_name(f".local_4060.pid.tmp.{my_pid}")
                try:
                    tmp_lock.write_text(str(my_pid), encoding="utf-8")
                    _replace_with_retry(tmp_lock, lock_file)
                except OSError:
                    tmp_lock.unlink(missing_ok=True)
                    return False
                return True
            if _pid_alive(existing_pid):
                print(f"[LOCAL] Another local worker is already running (PID {existing_pid}); exiting.", file=sys.stderr)
                return False
            if not _safe_unlink_if_unchanged(lock_file, orig_stat):
                return False
        else:
            try:
                os.write(fd, str(my_pid).encode("utf-8"))
                os.fsync(fd)
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    lock_file.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            else:
                os.close(fd)
            return True
    return False


def _log_gpu_status() -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    if not torch.cuda.is_available():
        print("[LOCAL] WARNING: torch is installed but CUDA is not available; training may fall back to CPU.", flush=True)
        return
    try:
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[LOCAL] CUDA GPU ready: {name} ({vram_gb:.1f} GB VRAM)", flush=True)
    except Exception:
        print("[LOCAL] CUDA GPU available.", flush=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    lock_file = Path(__file__).resolve().parent / ".local_4060.pid"
    parser = argparse.ArgumentParser(description="AI-Hub Local NVIDIA GPU Worker")
    parser.add_argument("--job-id", default=None, help="Optional specific job_id to claim")
    args = parser.parse_args()

    try:
        args.job_id = _validate_job_id(args.job_id)
    except ValueError as exc:
        _release_parent_handoff_lock(lock_file)
        parser.error(str(exc))

    if not _acquire_lock(lock_file):
        raise SystemExit(1)

    _set_windows_keep_awake(True)
    try:
        _log_gpu_status()

        from worker_wrapper import parse_wall_seconds, validate_worker_env
        from engines.train_unsloth import run_qlora_worker

        # P1-08: Re-strip admin/webhook secrets after train_unsloth import (which calls load_dotenv).
        _strip_admin_secrets()

        validate_worker_env()
        wall_sec = parse_wall_seconds(34200)
        run_qlora_worker(backend="local_4060", max_wall_seconds=wall_sec, job_id=args.job_id)
    finally:
        _set_windows_keep_awake(False)
        try:
            pid_text = lock_file.read_text(encoding="utf-8").strip()
            if pid_text == str(os.getpid()):
                lock_file.unlink(missing_ok=True)
        except (OSError, UnicodeDecodeError):
            pass


if __name__ == "__main__":
    main()
