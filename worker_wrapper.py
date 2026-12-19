# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import concurrent.futures.thread as _cf_thread
import hashlib
import http.client
import inspect
import json
import math
import os
import random
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable


if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class PreemptRequestedError(RuntimeError):
    """Raised by stage handlers (e.g., vision_worker wall-clock cap) to trigger graceful preemption."""

    is_preempt: bool = True


_ACTIVE_STEP_LOCK = threading.Lock()
_ACTIVE_STEP_SETTER: Callable[[int], None] | None = None


def report_stage_step(step: int) -> None:
    """Thread-safe helper for stage handlers to report progress to the active heartbeat loop."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return
    with _ACTIVE_STEP_LOCK:
        setter = _ACTIVE_STEP_SETTER
    if setter is not None:
        setter(step)


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"), "Bearer [REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9_]{8,}"), "hf_[REDACTED]"),
    (re.compile(r"\bgsk_[A-Za-z0-9_]{8,}"), "gsk_[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "sk-[REDACTED]"),
    (
        re.compile(r"(?i)\b(token|api_?key|secret|password|auth|key)=([^&\s\"'<>]{4,})"),
        r"\1=[REDACTED]",
    ),
)


def redact_secrets(text: str) -> str:
    """Redact credentials/tokens from error strings before sending them to the Control Plane."""
    if not text:
        return ""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 3xx redirects so Authorization headers can never leak to another host or HTTP."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked to protect Authorization header",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())
_ORIG_URLOPEN = urllib.request.urlopen


def _urlopen_no_redirect(req: urllib.request.Request, timeout: float = 20) -> Any:
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree, clearing Windows read-only attributes on PermissionError."""

    def _on_error(func: Any, p: str, _exc_info: Any) -> None:
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            func(p)
        except OSError:
            pass

    if not path.exists():
        return
    try:
        shutil.rmtree(path, onerror=_on_error)
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


def _require_int(value: Any, name: str, default: int | None = None) -> int:
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"{name} must be an integer, got None")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool ({value!r})")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be an integer, got float ({value!r})")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _is_reaped_409(he: urllib.error.HTTPError) -> bool:
    """Return True when an HTTP 409 error body indicates stale/reaped worker ownership."""
    try:
        body_bytes = getattr(he, "_cached_body", None)
        if body_bytes is None:
            body_bytes = he.read() if hasattr(he, "read") else b""
            try:
                setattr(he, "_cached_body", body_bytes)
            except Exception:
                pass
        body = body_bytes.decode("utf-8", errors="replace").lower() if isinstance(body_bytes, (bytes, bytearray)) else str(body_bytes).lower()
    except Exception:
        body = ""
    if not body.strip():
        return True
    if any(tok in body for tok in ("ckpt", "checkpoint", "duplicate", "already exists", "unique")):
        if not any(tok in body for tok in ("stale", "reaped", "not_running", "not running", "worker_instance")):
            return False
    if any(tok in body for tok in ("stale", "reaped", "not_running", "not running", "worker_instance", "owner")):
        return True
    return True


def _detach_executor_threads(executor: concurrent.futures.ThreadPoolExecutor) -> None:
    """Prevent Python's atexit _python_exit from hanging indefinitely on a timed-out upload thread."""
    threads = getattr(executor, "_threads", None)
    if not threads:
        return
    for t in list(threads):
        try:
            _cf_thread._threads_queues.pop(t, None)
        except Exception:
            pass


class FeistelDataCursor:

    def __init__(self, dataset_len: int, seed: int = 42, start_idx: int = 0) -> None:
        dataset_len = _require_int(dataset_len, "dataset_len")
        seed = _require_int(seed, "seed", default=42)
        start_idx = _require_int(start_idx, "start_idx", default=0)
        if dataset_len <= 0:
            raise ValueError("dataset_len must be > 0")
        self.n = dataset_len
        self.seed = int(seed) & 0x7FFFFFFF
        self.idx = start_idx % dataset_len
        bits = max(2, math.ceil(math.log2(dataset_len)))
        if bits % 2 != 0:
            bits += 1
        self.half_bits = bits // 2
        self.half_mask = (1 << self.half_bits) - 1

    def _round_fn(self, right: int, round_idx: int) -> int:
        x = (right ^ self.seed ^ (round_idx * 0x9E3779B9)) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
        return (x ^ (x >> 16)) & self.half_mask

    def _permute(self, val: int) -> int:
        left = (val >> self.half_bits) & self.half_mask
        right = val & self.half_mask
        for r in range(4):
            left, right = right, left ^ self._round_fn(right, r)
        return (left << self.half_bits) | right

    def sample_index(self, cursor_pos: int) -> int:
        if self.n == 1:
            return 0
        x = cursor_pos % self.n
        while True:
            x = self._permute(x)
            if x < self.n:
                return x

    def next_batch_indices(self, batch_size: int) -> list[int]:
        batch_size = _require_int(batch_size, "batch_size")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        out = [self.sample_index((self.idx + i) % self.n) for i in range(batch_size)]
        self.idx = (self.idx + batch_size) % self.n
        return out


class ZClipGuard:
    def __init__(self, window: int = 50, z_thresh: float = 3.5) -> None:
        self.window = max(1, int(window))
        self.history: deque[float] = deque(maxlen=self.window)
        self.z_thresh = float(z_thresh)

    def check(self, grad_norm: float) -> tuple[bool, float]:
        if isinstance(grad_norm, bool) or not isinstance(grad_norm, (int, float)) or not math.isfinite(float(grad_norm)):
            return False, float("inf")
        grad_norm = float(grad_norm)
        if len(self.history) < 10:
            self.history.append(grad_norm)
            return True, 0.0
        mean = sum(self.history) / len(self.history)
        var = sum((x - mean) ** 2 for x in self.history) / len(self.history)
        std_floor = max(1e-3, abs(mean) * 0.05)
        std = max(math.sqrt(var), std_floor)
        z = (grad_norm - mean) / std
        if z > self.z_thresh:
            return False, z
        self.history.append(grad_norm)
        return True, z

    def state_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "z_thresh": self.z_thresh,
            "history": list(self.history),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        hist = state.get("history")
        if isinstance(hist, list):
            clean = [
                float(x)
                for x in hist
                if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
            ]
            self.history = deque(clean[-self.window :], maxlen=self.window)


class HubClient:
    def __init__(self, base_url: str, token: str) -> None:
        clean_url = (base_url or "").strip()
        clean_token = (token or "").strip()
        parsed = urllib.parse.urlparse(clean_url)
        is_local = (
            parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "localhost", "::1")
            and parsed.username is None
            and parsed.password is None
        )
        is_https = parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None and parsed.password is None
        if not (is_https or is_local):
            raise ValueError("AI_HUB_URL must use https://")
        self.base_url = clean_url.rstrip("/")
        self.token = clean_token

    def post(self, path: str, payload: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        last_exc: Exception | None = None
        attempts = max(1, int(max_retries))
        for attempt in range(attempts):
            req = urllib.request.Request(
                f"{self.base_url}{path}",
                data=data,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                    "User-Agent": "AI-Hub-Worker/2.0",
                },
                method="POST",
            )
            try:
                with _urlopen_no_redirect(req, timeout=20) as resp:
                    raw = resp.read().decode("utf-8")
                    decoded = json.loads(raw)
                    if not isinstance(decoded, dict):
                        raise ValueError(f"Expected JSON object from {path}, got {type(decoded).__name__}")
                    return decoded
            except urllib.error.HTTPError as he:
                last_exc = he
                if he.code in (429, 502, 503, 504) and attempt + 1 < attempts:
                    try:
                        he.close()
                    except Exception:
                        pass
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.6))
                    continue
                raise
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                json.JSONDecodeError,
                UnicodeDecodeError,
                ValueError,
            ) as ne:
                last_exc = ne
                if attempt + 1 < attempts:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.6))
                    continue
                raise
        raise RuntimeError(f"Hub POST {path} failed: {last_exc}")


def claim_job(
    hub: HubClient,
    backend: str,
    worker_instance_id: str,
    engine: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Claim a runnable job from the Control Plane with max_retries=1 (non-idempotent)."""
    resolved_job_id = (job_id or os.environ.get("AI_HUB_TARGET_JOB_ID") or "").strip() or None
    claim_payload: dict[str, Any] = {
        "backend": backend,
        "worker_instance_id": worker_instance_id,
    }
    if engine is not None and str(engine).strip():
        claim_payload["engine"] = str(engine).strip().lower()
    if resolved_job_id:
        claim_payload["job_id"] = resolved_job_id
    return hub.post("/jobs/claim", claim_payload, max_retries=1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


REQUIRED_WORKER_ENV = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")


def _parse_min_vram_gb(default: float = 5.5) -> float:
    raw = (os.environ.get("LOCAL_MIN_VRAM_GB") or "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid LOCAL_MIN_VRAM_GB={raw!r}") from exc
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"LOCAL_MIN_VRAM_GB must be a finite non-negative number, got {val}")
    return val


def validate_worker_env(required: tuple[str, ...] = REQUIRED_WORKER_ENV) -> None:
    missing = [k for k in required if not (os.environ.get(k) or "").strip()]
    if missing:
        raise RuntimeError(f"Missing or empty required environment variable(s): {', '.join(missing)}")
    url = os.environ["AI_HUB_URL"].strip()
    parsed = urllib.parse.urlparse(url)
    is_local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if not ((parsed.scheme == "https" and parsed.hostname) or is_local) or parsed.username or parsed.password:
        raise RuntimeError("AI_HUB_URL must start with https:// (or http://127.0.0.1 for local dev)")


def parse_wall_seconds(default: int) -> int:
    raw = (os.environ.get("MAX_WALL_SECONDS") or "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"MAX_WALL_SECONDS must be an integer, got {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"MAX_WALL_SECONDS must be > 0, got {val}")
    return val


def _should_abort_zero_step(
    current_step: int,
    elapsed_sec: float,
    timeout_sec: float,
    start_step: int = 0,
) -> bool:
    return timeout_sec > 0 and current_step <= start_step and elapsed_sec >= timeout_sec


def check_local_vram_gb(min_free_gb: float = 5.5) -> None:
    try:
        import torch
        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            free_gb = free_b / (1024 ** 3)
            if free_gb < min_free_gb:
                raise RuntimeError(f"Insufficient free VRAM: {free_gb:.2f} GB < {min_free_gb:.2f} GB")
    except ImportError:
        pass


_RATES_PER_SEC: dict[str, float] = {
    "modal_l4": 0.00022,
    "modal_a100": 0.00064,
}


def estimate_cost_cents(backend: str, elapsed_sec: float) -> int:
    rate = _RATES_PER_SEC.get(backend, 0.0)
    if rate <= 0 or elapsed_sec <= 0:
        return 0
    return int(math.ceil(rate * elapsed_sec * 100))


def _estimate_cumulative_cents(backend: str, cumulative_sec: float) -> int:
    rate = _RATES_PER_SEC.get(backend, 0.0)
    if rate <= 0 or cumulative_sec <= 0:
        return 0
    return int(math.ceil(rate * cumulative_sec * 100))


def _format_exc_error(exc: BaseException) -> str:
    msg = str(exc).strip()
    return redact_secrets(msg if msg else type(exc).__name__)


_LEGACY_TASK_TYPES: frozenset[str] = frozenset({"sft_lora", "vision"})


def _keep_ckpt_dir_enabled() -> bool:
    for key in ("AI_HUB_KEEP_CKPT_DIR", "AI_HUB_DEBUG_KEEP_CKPT"):
        if (os.environ.get(key) or "").strip().lower() in ("1", "true", "yes"):
            return True
    return False


def _extract_zclip_state(latest_ckpt: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(latest_ckpt, dict):
        return None
    raw: Any = latest_ckpt.get("zclip_state")
    if raw is None:
        raw = latest_ckpt.get("zclip_state_json")
    if raw is None and isinstance(latest_ckpt.get("metadata"), dict):
        raw = latest_ckpt["metadata"].get("zclip_state")
    if isinstance(raw, str):
        raw_str = raw.strip()
        if not raw_str:
            return None
        try:
            raw = json.loads(raw_str)
        except Exception:
            return None
    return raw if isinstance(raw, dict) else None


def is_pluggable_task_type(task_type: str | None, engine: str | None = None) -> bool:
    """Return True if (task_type, engine) resolves to a non-legacy registered engine."""
    norm_task = (task_type or "").strip().lower()
    norm_engine = (engine or "").strip().lower()
    if not norm_task and not norm_engine:
        return False
    try:
        from engines.registry import resolve_engine
    except ImportError:
        return False
    try:
        entry = resolve_engine(norm_engine or None, norm_task or None)
    except ValueError:
        return False
    return entry.task_type not in _LEGACY_TASK_TYPES and entry.execution_mode != "subprocess"


def dispatch_pluggable_job(
    config: dict[str, Any],
    *,
    backend: str,
    stage: str = "train",
    job_id: str = "",
    work_dir: Path | str | None = None,
    max_wall_seconds: float = 0.0,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Dispatch a non-legacy registered task_type via engines.registry + engines.multimodal_worker."""
    from engines.base import EngineSpec
    from engines.multimodal_worker import run_spec
    from engines.registry import check_backend_allowed, check_stage_allowed, resolve_engine

    task_type = str(config.get("task_type") or "").strip().lower()
    engine = str(config.get("engine") or "").strip().lower()
    entry = resolve_engine(engine or None, task_type or None)
    if entry.task_type in _LEGACY_TASK_TYPES or entry.execution_mode == "subprocess":
        raise ValueError(
            f"Task type {entry.task_type!r} is a legacy subprocess engine and must use its dedicated worker."
        )
    if not check_backend_allowed(entry, backend):
        raise ValueError(f"Backend {backend!r} is not allowed for task_type {entry.task_type!r}")
    if not check_stage_allowed(entry, stage):
        raise ValueError(f"Stage {stage!r} is not allowed for task_type {entry.task_type!r}")

    resolved_out = str(work_dir) if work_dir is not None else str(config.get("output_dir") or "./outputs")
    spec = EngineSpec.from_dict(
        {
            **config,
            "engine": engine or entry.family,
            "task_type": entry.task_type,
            "family": entry.family,
            "modality": entry.modality,
            "backend": backend,
            "stage": stage,
            "job_id": job_id,
            "output_dir": resolved_out,
            "max_wall_sec": float(max_wall_seconds or config.get("max_wall_sec") or 0.0),
        }
    )
    result = run_spec(spec, work_dir=work_dir)
    if (should_stop is not None and should_stop()) or result.status == "preempted":
        raise PreemptRequestedError(result.error or "preempted")
    if result.status not in ("completed", "ok"):
        raise RuntimeError(result.error or f"Pluggable engine {entry.task_type} failed with status={result.status}")
    return result.to_dict()


def run_resilient_job(
    backend: str,
    worker_instance_id: str,
    train_step_fn: Callable[[dict[str, Any], int, list[int]], tuple[float, float]],
    save_ckpt_fn: Callable[[Path, int], None],
    upload_ckpt_fn: Callable[[Path, str], str],
    load_ckpt_fn: Callable[[str, str, Path], None] | None = None,
    init_fn: Callable[[dict[str, Any]], int] | None = None,
    eval_fn: Callable[[dict[str, Any]], float | None] | None = None,
    stage_handlers: dict[str, Callable[[dict[str, Any]], float | None]] | None = None,
    job_id: str | None = None,
    engine: str | None = None,
    dataset_len: int = 1000,
    dataset_sha256: str = "",
    dataset_sha256_fn: Callable[[], str] | None = None,
    max_wall_seconds: int = 39600,
    ckpt_every_steps: int = 200,
    upload_timeout_s: float = 300.0,
) -> None:
    is_master = os.environ.get("RANK", "0") == "0"

    hub = HubClient(os.environ["AI_HUB_URL"], os.environ["AI_HUB_WORKER_TOKEN"])
    if not is_master:
        return

    worker_instance_id = f"{worker_instance_id[:44]}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    claim = claim_job(hub, backend, worker_instance_id, engine=engine, job_id=job_id)
    job = claim.get("job")
    if not isinstance(job, dict) or not job:
        print(f"[AI-HUB] No runnable job for {backend}: {claim.get('reason')}")
        return

    job_id = str(job["job_id"])
    # P1-02: sync canonical worker_instance_id returned by Control Plane after sanitization.
    worker_instance_id = str(job.get("worker_instance_id") or worker_instance_id)
    stage = str(job.get("stage", "train"))
    try:
        config = json.loads(job["config_json"])
        if not isinstance(config, dict):
            raise ValueError("config_json must decode to an object")
    except Exception as cfg_exc:
        try:
            hub.post(
                "/jobs/finish",
                {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": "failed",
                    "elapsed_sec": 0,
                    "cumulative_elapsed_sec": 0,
                    "cost_cents": 0,
                    "error": redact_secrets(f"Invalid config_json: {cfg_exc}"),
                },
            )
        except Exception as finish_exc:
            print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise

    if backend == "local_4060":
        model_id_norm = str(config.get("model_id") or "").strip().lower()
        skip_vram_gate = (
            model_id_norm == "smoke-test"
            or bool(config.get("skip_vram_check"))
            or (os.environ.get("AI_HUB_SKIP_VRAM_CHECK") or "").strip().lower() in ("1", "true", "yes")
        )
        if not skip_vram_gate:
            min_vram_gb = _parse_min_vram_gb(5.5)
            if min_vram_gb > 0:
                try:
                    check_local_vram_gb(min_vram_gb)
                except Exception as vram_exc:
                    try:
                        hub.post(
                            "/jobs/finish",
                            {
                                "job_id": job_id,
                                "backend": backend,
                                "worker_instance_id": worker_instance_id,
                                "outcome": "preempted",
                                "elapsed_sec": 0,
                                "cumulative_elapsed_sec": 0,
                                "cost_cents": 0,
                                "error": _format_exc_error(vram_exc),
                            },
                        )
                    except Exception as finish_exc:
                        print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
                    raise

    latest_ckpt = claim.get("latest_checkpoint")
    if latest_ckpt is not None and not isinstance(latest_ckpt, dict):
        latest_ckpt = None
    start_step = _require_int(latest_ckpt["step"], "latest_checkpoint.step") if latest_ckpt else 0

    now_init = time.monotonic()
    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "step": start_step,
        "loss": None,
        "gnorm": None,
        "tokens": 0,
        "remote_action": "continue",
        "preempt": False,
        "reaped": False,
        "preempt_reason": "",
        "last_hb_ts": now_init,
        "started_ts": now_init,
        "reported_sec": 0,
        "reported_cents": 0,
        "upload_failed": False,
    }
    stop_hb = threading.Event()
    finish_started = threading.Event()
    cancel_hard_kill = threading.Event()
    hard_kill_armed = [False]
    last_hb_tokens = [0]

    # P0-11: Lock-free signal handler — never call threading.Event.set() inside a signal handler.
    prev_sigterm = None
    prev_sigint = None
    prev_sigbreak = None
    is_main = threading.current_thread() is threading.main_thread()
    sig_event = threading.Event()
    sig_flag = [False]
    sig_reason = [""]

    def _handle_signal(signum: int, _frame: Any) -> None:
        sig_reason[0] = f"signal_{signum}"
        sig_flag[0] = True
        prev = prev_sigterm if signum == signal.SIGTERM else (prev_sigint if signum == signal.SIGINT else prev_sigbreak)
        if callable(prev):
            try:
                prev(signum, _frame)
            except Exception:
                pass

    def _is_signaled() -> bool:
        if os.environ.get("AI_HUB_PREEMPT_REQUESTED") == "1":
            if not sig_reason[0]:
                sig_reason[0] = "env_preempt_requested"
            sig_flag[0] = True
        if sig_flag[0]:
            if not sig_event.is_set():
                sig_event.set()
            return True
        return sig_event.is_set()

    def _restore_signals() -> None:
        if is_main:
            if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
                signal.signal(signal.SIGBREAK, prev_sigbreak)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)

    if is_main:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigbreak = signal.getsignal(signal.SIGBREAK) if hasattr(signal, "SIGBREAK") else None
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _handle_signal)

    def _state_flag(key: str) -> Any:
        with state_lock:
            return state[key]

    def _job_meta_fields() -> dict[str, str]:
        bs_val = config.get("global_batch_size", "na")
        lr_val = config.get("effective_lr", config.get("lr", "na"))
        seq_val = config.get("seq_len", "na")
        return {
            "model_family": str(config.get("model_id", "unknown")),
            "config_signature": f"bs={bs_val},lr={lr_val},seq={seq_val}",
        }

    def _arm_hard_kill(reason: str) -> None:
        """P0-18: Hard-kill watchdog timer if graceful checkpoint save hangs."""
        with state_lock:
            if hard_kill_armed[0]:
                return
            hard_kill_armed[0] = True
        try:
            _raw_grace = (os.environ.get("HARD_KILL_GRACE_SEC") or "").strip()
            grace_sec = float(_raw_grace) if _raw_grace else max(90.0, float(os.environ.get("UPLOAD_TIMEOUT_SEC") or "300") + 60.0)
        except ValueError:
            grace_sec = 90.0
        grace_sec = max(1.0, grace_sec)

        def _watchdog() -> None:
            if cancel_hard_kill.wait(grace_sec):
                return
            print(
                f"[AI-HUB] Hard-kill watchdog escalating to SIGTERM for {job_id} ({reason}) after {grace_sec:.0f}s grace.",
                file=sys.stderr,
                flush=True,
            )
            sig_flag[0] = True
            try:
                if os.name != "nt":
                    os.kill(os.getpid(), signal.SIGTERM)
            except OSError:
                pass
            if cancel_hard_kill.wait(15.0):
                return
            print(
                f"[AI-HUB] Hard-kill watchdog forcing os._exit(137) for {job_id} ({reason}).",
                file=sys.stderr,
                flush=True,
            )
            os._exit(137)

        threading.Thread(target=_watchdog, daemon=True, name="ai-hub-hard-kill").start()

    def _sample_vram_mb() -> int | None:
        try:
            import torch
            if torch.cuda.is_available():
                alloc_mb = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
                if alloc_mb > 0:
                    return alloc_mb
        except Exception:
            pass
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                vals = [int(ln.strip()) for ln in res.stdout.splitlines() if ln.strip().isdigit()]
                if vals:
                    return max(vals)
        except Exception:
            pass
        return None

    def _consume_elapsed_and_cost() -> tuple[int, int, int]:
        """Return (delta_sec, cumulative_sec, delta_cents) without double-counting."""
        with state_lock:
            now = time.monotonic()
            cum_sec = max(state["reported_sec"], int(now - state["started_ts"]))
            delta_sec = max(0, cum_sec - state["reported_sec"])
            total_cents = _estimate_cumulative_cents(backend, cum_sec)
            delta_cents = max(0, total_cents - state["reported_cents"])
            state["reported_sec"] = cum_sec
            state["reported_cents"] = total_cents
            state["last_hb_ts"] = now
            return delta_sec, cum_sec, delta_cents

    def _compute_exc_outcome(exc: BaseException) -> str:
        preempt_reason = str(_state_flag("preempt_reason") or "")
        if preempt_reason.startswith("zero_step_timeout_"):
            return "failed"
        remote_act = str(_state_flag("remote_action") or "continue")
        is_preempt = (
            _is_signaled()
            or bool(_state_flag("preempt"))
            or bool(getattr(exc, "is_preempt", False))
            or isinstance(exc, (KeyboardInterrupt, SystemExit))
        )
        if is_preempt:
            return remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
        return "failed"

    hb_thread_ref: list[threading.Thread | None] = [None]
    keep_ckpt_dir = _keep_ckpt_dir_enabled()

    def _safe_finish(payload: dict[str, Any]) -> None:
        finish_started.set()
        stop_hb.set()
        active_hb = hb_thread_ref[0]
        if active_hb is not None and active_hb.is_alive() and active_hb is not threading.current_thread():
            active_hb.join(timeout=5.0)
        if "error" in payload and payload["error"] is not None:
            payload = dict(payload)
            payload["error"] = redact_secrets(str(payload["error"]))
        try:
            hub.post("/jobs/finish", payload)
        except urllib.error.HTTPError as he:
            if he.code == 409:
                with state_lock:
                    state["reaped"] = True
                return
            raise

    # P1-88 & P2-12: Validate job_id path safety and set up ckpt_dir safely.
    if not job_id or "/" in job_id or "\\" in job_id or job_id in (".", "..") or ".." in Path(job_id).parts:
        _restore_signals()
        try:
            _safe_finish(
                {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": "failed",
                    "elapsed_sec": 0,
                    "cumulative_elapsed_sec": 0,
                    "cost_cents": 0,
                    "error": f"Invalid job_id path: {job_id}",
                    **_job_meta_fields(),
                }
            )
        except Exception as finish_exc:
            print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise ValueError(f"Invalid job_id path: {job_id}")

    env_ckpt_tmp = (os.environ.get("CKPT_TMP_DIR") or "").strip()
    ckpt_dir: Path
    if env_ckpt_tmp:
        ckpt_root = Path(env_ckpt_tmp).resolve()
        ckpt_dir = (ckpt_root / job_id).resolve()
        if ckpt_dir == ckpt_root or not ckpt_dir.is_relative_to(ckpt_root):
            _restore_signals()
            try:
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": "failed",
                        "elapsed_sec": 0,
                        "cumulative_elapsed_sec": 0,
                        "cost_cents": 0,
                        "error": f"Invalid job_id path: {job_id}",
                        **_job_meta_fields(),
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
            raise ValueError(f"Invalid job_id path: {job_id}")
    else:
        try:
            ckpt_dir = Path(tempfile.mkdtemp(prefix="ai_hub_ckpts_"))
        except Exception as mk_exc:
            _restore_signals()
            try:
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": "failed",
                        "elapsed_sec": 0,
                        "cumulative_elapsed_sec": 0,
                        "cost_cents": 0,
                        "error": _format_exc_error(mk_exc),
                        **_job_meta_fields(),
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
            raise

    is_stage_handler_job = bool(stage_handlers and stage in stage_handlers)

    def _hb_loop() -> None:
        consecutive_failures = 0
        max_hb_failures = 5
        while not stop_hb.wait(60):
            if _is_signaled():
                pass
            with state_lock:
                now = time.monotonic()
                started_ts = state["started_ts"]
                cur_step = state["step"]
                cur_loss = state["loss"]
                cur_gnorm = state["gnorm"]
                cur_tokens = state["tokens"]
                prev_reported_sec = state["reported_sec"]
                prev_reported_cents = state["reported_cents"]
                cum_sec = max(prev_reported_sec, int(now - started_ts))
                delta_sec = max(1, cum_sec - prev_reported_sec)
                total_cents = _estimate_cumulative_cents(backend, cum_sec)
                delta_cents = max(0, total_cents - prev_reported_cents)
            delta_tok = max(0, cur_tokens - last_hb_tokens[0])
            raw_zto = os.environ.get("ZERO_STEP_TIMEOUT_SEC", "0").strip()
            try:
                zto_sec = int(raw_zto) if raw_zto else 0
            except ValueError:
                zto_sec = 0
            # P0-03: Only disable zero-step watchdog when this stage is handled by stage_handlers;
            # compare cur_step <= start_step and return immediately so server can reap if main thread hangs.
            if (not is_stage_handler_job) and _should_abort_zero_step(
                cur_step, now - started_ts, zto_sec, start_step=start_step
            ):
                with state_lock:
                    state["preempt"] = True
                    state["preempt_reason"] = f"zero_step_timeout_{zto_sec}s"
                    if state["remote_action"] == "continue":
                        state["remote_action"] = "abort"
                sig_flag[0] = True
                sig_event.set()
                _arm_hard_kill(f"zero_step_timeout_{zto_sec}s")
                return
            tps = round(delta_tok / delta_sec, 2) if delta_tok > 0 else None
            try:
                resp = hub.post(
                    "/jobs/heartbeat",
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "step": cur_step,
                        "elapsed_sec": delta_sec,
                        "cumulative_elapsed_sec": cum_sec,
                        "cost_cents": delta_cents,
                        "loss": cur_loss,
                        "grad_norm": cur_gnorm,
                        "lr": config.get("effective_lr", config.get("lr")),
                        "vram_mb": _sample_vram_mb(),
                        "tokens_per_sec": tps,
                    },
                    max_retries=2,
                )
                consecutive_failures = 0
                with state_lock:
                    if cum_sec > state["reported_sec"]:
                        state["reported_sec"] = cum_sec
                    if total_cents > state["reported_cents"]:
                        state["reported_cents"] = total_cents
                    if now > state["last_hb_ts"]:
                        state["last_hb_ts"] = now
                    last_hb_tokens[0] = cur_tokens
                action = str(resp.get("action", "continue"))
                resp_reason = str(resp.get("reason", ""))
                if action != "continue":
                    with state_lock:
                        if state["remote_action"] not in ("cancelled", "paused", "pruned"):
                            state["remote_action"] = action
                        state["preempt"] = True
                        state["preempt_reason"] = resp_reason or f"remote_{action}"
                    if action in ("monthly_budget_cap", "abort") or "budget" in resp_reason.lower():
                        _arm_hard_kill(resp_reason or action)
            except urllib.error.HTTPError as he:
                if he.code == 409:
                    with state_lock:
                        state["remote_action"] = "abort"
                        state["reaped"] = True
                        state["preempt"] = True
                        state["preempt_reason"] = "reaped_409"
                    _arm_hard_kill("reaped_409")
                    return
                consecutive_failures += 1
                print(
                    f"[AI-HUB] Heartbeat failed ({consecutive_failures}/{max_hb_failures}) for {job_id}: {he}",
                    file=sys.stderr,
                )
                if consecutive_failures >= max_hb_failures:
                    with state_lock:
                        state["preempt"] = True
                        state["preempt_reason"] = f"hb_outage_{consecutive_failures}"
                        if state["remote_action"] == "continue":
                            state["remote_action"] = "abort"
                    sig_flag[0] = True
                    sig_event.set()
                    _arm_hard_kill(f"hb_outage_{consecutive_failures}")
                    return
            except Exception as hb_exc:
                consecutive_failures += 1
                print(
                    f"[AI-HUB] Heartbeat failed ({consecutive_failures}/{max_hb_failures}) for {job_id}: {hb_exc}",
                    file=sys.stderr,
                )
                if consecutive_failures >= max_hb_failures:
                    with state_lock:
                        state["preempt"] = True
                        state["preempt_reason"] = f"hb_outage_{consecutive_failures}"
                        if state["remote_action"] == "continue":
                            state["remote_action"] = "abort"
                    sig_flag[0] = True
                    sig_event.set()
                    _arm_hard_kill(f"hb_outage_{consecutive_failures}")
                    return

    def _set_active_step(s: int) -> None:
        with state_lock:
            if s > state["step"]:
                state["step"] = s

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    try:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    except Exception as mkdir_exc:
        _restore_signals()
        try:
            _safe_finish(
                {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": "failed",
                    "elapsed_sec": 0,
                    "cumulative_elapsed_sec": 0,
                    "cost_cents": 0,
                    "error": _format_exc_error(mkdir_exc),
                    **_job_meta_fields(),
                }
            )
        except Exception as finish_exc:
            print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise

    hb_thread_ref[0] = hb_thread
    hb_thread.start()

    def _sanitize_score(score: Any, label: str) -> float | None:
        if score is None:
            return None
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            print(
                f"[AI-HUB] Dropping invalid/non-finite {label}={score!r} for {job_id}",
                file=sys.stderr,
                flush=True,
            )
            return None
        return float(score)

    if is_stage_handler_job and stage_handlers is not None:
        finish_attempted = False
        prev_setter = None
        with _ACTIVE_STEP_LOCK:
            global _ACTIVE_STEP_SETTER
            prev_setter = _ACTIVE_STEP_SETTER
            _ACTIVE_STEP_SETTER = _set_active_step
        try:
            handler = stage_handlers[stage]
            params = inspect.signature(handler).parameters
            should_stop_param = params.get("should_stop")
            accepts_should_stop = (
                (
                    should_stop_param is not None
                    and should_stop_param.kind
                    in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                )
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
            started_ts_stage = _state_flag("started_ts")
            if accepts_should_stop:
                stage_score = handler(
                    config,
                    should_stop=lambda: (
                        _is_signaled()
                        or _state_flag("preempt")
                        or _state_flag("reaped")
                        or (time.monotonic() - started_ts_stage) >= max_wall_seconds
                    ),
                )
            else:
                stage_score = handler(config)
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not _state_flag("reaped"):
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                wall_hit = (time.monotonic() - started_ts_stage) >= max_wall_seconds
                remote_act = str(_state_flag("remote_action") or "continue")
                if _is_signaled() or _state_flag("preempt") or wall_hit:
                    stage_outcome = remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
                else:
                    stage_outcome = "completed"
                fp: dict[str, Any] = {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": stage_outcome,
                    "elapsed_sec": final_elapsed,
                    "cumulative_elapsed_sec": cum_sec,
                    "cost_cents": final_cents,
                }
                if stage_outcome == "completed":
                    clean_stage_score = _sanitize_score(stage_score, "stage_score")
                    if clean_stage_score is not None:
                        fp["eval_score"] = clean_stage_score
                else:
                    fp["error"] = sig_reason[0] or _state_flag("preempt_reason") or ("wall_clock_cap" if wall_hit else stage_outcome)
                finish_attempted = True
                _safe_finish(fp)
        except BaseException as exc:
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not finish_attempted and not _state_flag("reaped"):
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                out_st = _compute_exc_outcome(exc)
                try:
                    finish_attempted = True
                    _safe_finish(
                        {
                            "job_id": job_id,
                            "backend": backend,
                            "worker_instance_id": worker_instance_id,
                            "outcome": out_st,
                            "elapsed_sec": final_elapsed,
                            "cumulative_elapsed_sec": cum_sec,
                            "cost_cents": final_cents,
                            "error": _format_exc_error(exc),
                            **_job_meta_fields(),
                        }
                    )
                except Exception as finish_exc:
                    print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
            raise
        finally:
            cancel_hard_kill.set()
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            with _ACTIVE_STEP_LOCK:
                _ACTIVE_STEP_SETTER = prev_setter
            _restore_signals()
            if not keep_ckpt_dir:
                _rmtree_force(ckpt_dir)
        return

    job_task_type = str(config.get("task_type") or job.get("task_type") or "").strip().lower()
    job_engine = str(config.get("engine") or job.get("engine") or engine or "").strip().lower()
    if (not is_stage_handler_job) and job_task_type and is_pluggable_task_type(job_task_type, job_engine):
        finish_attempted = False
        started_ts_plug = _state_flag("started_ts")
        try:
            dispatch_cfg = dict(config)
            dispatch_cfg.setdefault("task_type", job_task_type)
            if job_engine:
                dispatch_cfg.setdefault("engine", job_engine)
            plug_result = dispatch_pluggable_job(
                dispatch_cfg,
                backend=backend,
                stage=stage,
                job_id=job_id,
                work_dir=ckpt_dir,
                max_wall_seconds=max_wall_seconds,
                should_stop=lambda: (
                    _is_signaled()
                    or _state_flag("preempt")
                    or _state_flag("reaped")
                    or (time.monotonic() - started_ts_plug) >= max_wall_seconds
                ),
            )
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not _state_flag("reaped"):
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                wall_hit = (time.monotonic() - started_ts_plug) >= max_wall_seconds
                remote_act = str(_state_flag("remote_action") or "continue")
                if _is_signaled() or _state_flag("preempt") or wall_hit:
                    plug_outcome = remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
                else:
                    plug_outcome = "completed"
                fp_plug: dict[str, Any] = {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": plug_outcome,
                    "elapsed_sec": final_elapsed,
                    "cumulative_elapsed_sec": cum_sec,
                    "cost_cents": final_cents,
                }
                if plug_outcome == "completed":
                    metrics = plug_result.get("metrics") if isinstance(plug_result, dict) else None
                    raw_score = metrics.get("eval_score") if isinstance(metrics, dict) else None
                    clean_score = _sanitize_score(raw_score, "eval_score")
                    if clean_score is not None:
                        fp_plug["eval_score"] = clean_score
                else:
                    fp_plug["error"] = sig_reason[0] or _state_flag("preempt_reason") or ("wall_clock_cap" if wall_hit else plug_outcome)
                finish_attempted = True
                _safe_finish(fp_plug)
        except BaseException as exc:
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not finish_attempted and not _state_flag("reaped"):
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                out_st = _compute_exc_outcome(exc)
                try:
                    finish_attempted = True
                    _safe_finish(
                        {
                            "job_id": job_id,
                            "backend": backend,
                            "worker_instance_id": worker_instance_id,
                            "outcome": out_st,
                            "elapsed_sec": final_elapsed,
                            "cumulative_elapsed_sec": cum_sec,
                            "cost_cents": final_cents,
                            "error": _format_exc_error(exc),
                            **_job_meta_fields(),
                        }
                    )
                except Exception as finish_exc:
                    print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
            raise
        finally:
            cancel_hard_kill.set()
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            _restore_signals()
            if not keep_ckpt_dir:
                _rmtree_force(ckpt_dir)
        return

    finish_attempted = False
    try:
        if stage not in ("train", "proxy_search"):
            raise ValueError(f"Unsupported stage for training worker: {stage}")
        max_steps = _require_int(job.get("max_steps"), "max_steps")
        batch_size = _require_int(config.get("global_batch_size", 16), "global_batch_size", default=16)
        seq_len = _require_int(config.get("seq_len", 1024), "seq_len", default=1024)
        if max_steps < 1 or batch_size < 1 or seq_len < 1:
            raise ValueError(f"Invalid bounds: max_steps={max_steps}, batch_size={batch_size}, seq_len={seq_len}")
        if init_fn is not None:
            resolved_len = _require_int(init_fn(config), "dataset_len")
            if resolved_len <= 0:
                raise ValueError(f"Empty dataset returned by init_fn (dataset_len={resolved_len})")
            dataset_len = resolved_len
        else:
            dataset_len = _require_int(dataset_len, "dataset_len")
            if dataset_len <= 0:
                raise ValueError(f"dataset_len must be > 0, got {dataset_len}")

        # P1-16: Resolve dataset_sha256 from explicit param, callback, or trainer attribute.
        if not (dataset_sha256 or "").strip():
            if dataset_sha256_fn is not None:
                dataset_sha256 = str(dataset_sha256_fn() or "").strip()
            elif init_fn is not None:
                owner = getattr(init_fn, "__self__", None)
                auto_sha = getattr(owner, "dataset_sha256", None) if owner is not None else None
                if auto_sha:
                    dataset_sha256 = str(auto_sha).strip()

        raw_seed = latest_ckpt["data_cursor_seed"] if latest_ckpt else config.get("seed", 42)
        cursor_seed = _require_int(raw_seed, "seed", default=42) & 0x7FFFFFFF
        if latest_ckpt:
            ckpt_sha = (latest_ckpt.get("dataset_sha256") or "").strip()
            cur_sha = (dataset_sha256 or "").strip()
            if ckpt_sha and cur_sha and ckpt_sha != cur_sha:
                raise ValueError(
                    f"Resume dataset_sha256 mismatch for {job_id}: checkpoint={ckpt_sha} != current={cur_sha}"
                )
            ckpt_ds_len = latest_ckpt.get("dataset_len")
            if ckpt_ds_len == dataset_len and isinstance(ckpt_ds_len, int) and not isinstance(ckpt_ds_len, bool) and ckpt_ds_len > 0:
                cursor_idx = _require_int(latest_ckpt["data_cursor_idx"], "data_cursor_idx", default=0)
            else:
                print(
                    f"[AI-HUB] Resetting data cursor_idx to 0 on resume for {job_id}: "
                    f"checkpoint dataset_len={ckpt_ds_len!r} vs current dataset_len={dataset_len!r}",
                    file=sys.stderr,
                    flush=True,
                )
                cursor_idx = 0
        else:
            cursor_idx = 0

        if latest_ckpt:
            if load_ckpt_fn is None:
                raise ValueError("latest_checkpoint present but load_ckpt_fn is None")
            resume_path = ckpt_dir / f"resume_{start_step}.safetensors"
            load_ckpt_fn(latest_ckpt["storage_uri"], latest_ckpt["sha256"], resume_path)
            resume_path.unlink(missing_ok=True)
    except BaseException as init_exc:
        cancel_hard_kill.set()
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        _restore_signals()
        if not finish_attempted and not _state_flag("reaped"):
            out_st = _compute_exc_outcome(init_exc)
            try:
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                finish_attempted = True
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": out_st,
                        "elapsed_sec": final_elapsed,
                        "cumulative_elapsed_sec": cum_sec,
                        "cost_cents": final_cents,
                        "error": _format_exc_error(init_exc),
                        **_job_meta_fields(),
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        if not keep_ckpt_dir:
            _rmtree_force(ckpt_dir)
        raise

    cursor = FeistelDataCursor(dataset_len=dataset_len, seed=cursor_seed, start_idx=cursor_idx)
    zclip = ZClipGuard()
    saved_zclip_state = _extract_zclip_state(latest_ckpt)
    if saved_zclip_state is not None:
        zclip.load_state_dict(saved_zclip_state)

    uploader = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_future: concurrent.futures.Future[Any] | None = None
    in_flight_step: int | None = None
    last_committed_step = start_step
    clean_exit = False
    timed_out_upload = False

    def _bound_ckpt_id(jid: str, cur_step: int, remote_suffix: str) -> str:
        suffix = f"-s{cur_step}{remote_suffix}"
        raw = f"{jid}{suffix}"
        if len(raw) <= 64:
            return raw
        if len(suffix) >= 64:
            h = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
            return f"{suffix[:51]}-{h}"
        h = hashlib.sha256(jid.encode("utf-8")).hexdigest()[:8]
        keep = 64 - len(suffix) - 1 - len(h)
        if keep > 0:
            return f"{jid[:keep]}-{h}{suffix}"
        return f"{h}{suffix}"[-64:]

    def _upload_and_commit(
        local_path: Path,
        cur_step: int,
        val_loss: float | None,
        gnorm: float | None,
        c_idx: int,
        remote_suffix: str = "",
        zclip_state: dict[str, Any] | None = None,
    ) -> None:
        should_unlink = False
        try:
            if finish_started.is_set() or _state_flag("reaped"):
                return
            digest = sha256_file(local_path)
            size_bytes = local_path.stat().st_size
            # P0-20: Content-addressed remote key with digest[:12] prevents stale worker overwrite.
            remote_key = f"{job_id}/step_{cur_step}{remote_suffix}_{digest[:12]}.safetensors"
            remote_uri = upload_ckpt_fn(local_path, remote_key)
            if finish_started.is_set() or _state_flag("reaped"):
                return
            hub.post(
                "/checkpoints",
                {
                    "ckpt_id": _bound_ckpt_id(job_id, cur_step, remote_suffix),
                    "job_id": job_id,
                    "worker_instance_id": worker_instance_id,
                    "step": cur_step,
                    "storage_uri": remote_uri,
                    "sha256": digest,
                    "size_bytes": size_bytes,
                    "data_cursor_seed": cursor.seed,
                    "data_cursor_idx": c_idx,
                    "dataset_len": dataset_len,
                    "dataset_sha256": dataset_sha256,
                    "val_loss": val_loss,
                    "grad_norm": gnorm,
                    "backend_used": backend,
                    **({"zclip_state": zclip_state} if zclip_state is not None else {}),
                },
            )
            with state_lock:
                state["upload_failed"] = False
            should_unlink = True
        except urllib.error.HTTPError as he:
            if he.code == 409 and _is_reaped_409(he):
                with state_lock:
                    state["remote_action"] = "abort"
                    state["reaped"] = True
                    state["preempt"] = True
                    state["preempt_reason"] = "reaped_409"
                should_unlink = True
                return
            with state_lock:
                state["upload_failed"] = True
            raise
        except Exception:
            with state_lock:
                state["upload_failed"] = True
            raise
        finally:
            if should_unlink:
                local_path.unlink(missing_ok=True)
                Path(f"{local_path}.opt.pt").unlink(missing_ok=True)

    start_time = time.monotonic()

    try:
        while _state_flag("step") < max_steps:
            if _state_flag("reaped"):
                print(f"[AI-HUB] Worker reaped (409) for {job_id}, aborting without overwrite.")
                return

            if _is_signaled() or _state_flag("preempt") or (time.monotonic() - start_time) >= max_wall_seconds:
                with state_lock:
                    reason = state["preempt_reason"] or sig_reason[0] or "wall_clock_cap"
                    remote_act = state["remote_action"]
                    cur_s = state["step"]
                    cur_l = state["loss"]
                    cur_g = state["gnorm"]
                if remote_act not in ("cancelled", "pruned"):
                    min_next_step = last_committed_step
                    prev_upload_err = False
                    if pending_future:
                        try:
                            pending_future.result(timeout=upload_timeout_s)
                            if in_flight_step is not None:
                                last_committed_step = in_flight_step
                                min_next_step = max(min_next_step, in_flight_step)
                        except TimeoutError as pend_exc:
                            timed_out_upload = True
                            prev_upload_err = True
                            reason = f"{reason}; prev_upload_err={_format_exc_error(pend_exc)}"
                        except Exception as pend_exc:
                            prev_upload_err = True
                            print(
                                f"[AI-HUB] Previous upload failed during preemption for {job_id}: {pend_exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                            reason = f"{reason}; prev_upload_err={_format_exc_error(pend_exc)}"
                        finally:
                            pending_future = None
                            in_flight_step = None
                    if cur_s > min_next_step and not _state_flag("reaped"):
                        try:
                            ckpt_name = (
                                f"step_{cur_s}_preempt_{os.getpid()}.safetensors"
                                if (timed_out_upload or prev_upload_err)
                                else f"step_{cur_s}.safetensors"
                            )
                            p = ckpt_dir / ckpt_name
                            save_ckpt_fn(p, cur_s)
                            remote_suffix = "_preempt" if (timed_out_upload or prev_upload_err) else ""
                            zclip_snap = zclip.state_dict()
                            preempt_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                            preempt_fut = preempt_exec.submit(
                                _upload_and_commit,
                                p,
                                cur_s,
                                cur_l,
                                cur_g,
                                cursor.idx,
                                remote_suffix,
                                zclip_snap,
                            )
                            try:
                                preempt_fut.result(timeout=upload_timeout_s)
                                if not _state_flag("reaped"):
                                    last_committed_step = cur_s
                            except TimeoutError:
                                timed_out_upload = True
                                _detach_executor_threads(preempt_exec)
                                reason = f"{reason}; ckpt_upload_timeout={upload_timeout_s}s"
                            finally:
                                preempt_exec.shutdown(wait=False, cancel_futures=True)
                        except Exception as pre_exc:
                            reason = f"{reason}; ckpt_save_err={_format_exc_error(pre_exc)}"
                if _state_flag("reaped"):
                    return
                if reason.startswith(("zero_step_timeout_", "hb_outage_")) or remote_act == "abort":
                    outcome = "failed"
                elif remote_act == "monthly_budget_cap":
                    outcome = "paused"
                elif remote_act in ("cancelled", "paused", "pruned"):
                    outcome = remote_act
                else:
                    outcome = "preempted"
                stop_hb.set()
                hb_thread.join(timeout=5.0)
                final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                finish_payload: dict[str, Any] = {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": outcome,
                    "elapsed_sec": final_elapsed,
                    "cumulative_elapsed_sec": cum_sec,
                    "cost_cents": final_cents,
                    "error": reason,
                }
                if outcome == "failed":
                    finish_payload.update(_job_meta_fields())
                finish_attempted = True
                _safe_finish(finish_payload)
                # P1-84: On cancelled/pruned, do not wait for stuck background upload.
                clean_exit = (not timed_out_upload) and (remote_act not in ("cancelled", "pruned"))
                return

            batch_indices = cursor.next_batch_indices(batch_size)
            loss, gnorm = train_step_fn(config, state["step"], batch_indices)
            ok, z_score = zclip.check(gnorm)
            if not ok or isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(float(loss)):
                raise RuntimeError(f"Guardrail trip at step {state['step']}: loss={loss}, gnorm={gnorm}, z={z_score:.2f}")

            with state_lock:
                state["loss"] = float(loss)
                state["gnorm"] = float(gnorm)
                state["step"] += 1
                state["tokens"] += batch_size * seq_len
                cur_step = state["step"]

            if ckpt_every_steps > 0 and cur_step % ckpt_every_steps == 0 and cur_step > last_committed_step:
                if pending_future:
                    try:
                        pending_future.result(timeout=upload_timeout_s)
                        if in_flight_step is not None and not _state_flag("reaped"):
                            last_committed_step = in_flight_step
                    except TimeoutError:
                        timed_out_upload = True
                        raise TimeoutError(f"Checkpoint upload timed out after {upload_timeout_s}s at step {in_flight_step}")
                    except Exception as pend_exc:
                        print(
                            f"[AI-HUB] Async checkpoint upload failed for {job_id} (step={in_flight_step}): {pend_exc}; continuing to save current step {cur_step}",
                            file=sys.stderr,
                            flush=True,
                        )
                    finally:
                        pending_future = None
                        in_flight_step = None
                    if _state_flag("reaped"):
                        continue
                if _state_flag("reaped"):
                    continue
                p = ckpt_dir / f"step_{cur_step}.safetensors"
                save_ckpt_fn(p, cur_step)
                pending_future = uploader.submit(_upload_and_commit, p, cur_step, float(loss), float(gnorm), cursor.idx, "", zclip.state_dict())
                in_flight_step = cur_step

        post_loop_upload_err = False
        if pending_future:
            try:
                pending_future.result(timeout=upload_timeout_s)
                if in_flight_step is not None and not _state_flag("reaped"):
                    last_committed_step = in_flight_step
            except TimeoutError:
                timed_out_upload = True
                raise TimeoutError(f"Post-loop checkpoint upload timed out after {upload_timeout_s}s at step {in_flight_step}")
            except Exception as pend_exc:
                post_loop_upload_err = True
                print(
                    f"[AI-HUB] Post-loop async checkpoint upload failed for {job_id} (step={in_flight_step}): {pend_exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                pending_future = None
                in_flight_step = None
        if _state_flag("step") > last_committed_step and not _state_flag("reaped"):
            final_step = _state_flag("step")
            remote_suffix = "_final" if post_loop_upload_err else ""
            p = ckpt_dir / (f"step_{final_step}_final.safetensors" if post_loop_upload_err else f"step_{final_step}.safetensors")
            save_ckpt_fn(p, final_step)
            try:
                _upload_and_commit(
                    p,
                    final_step,
                    _state_flag("loss"),
                    _state_flag("gnorm"),
                    cursor.idx,
                    remote_suffix=remote_suffix,
                    zclip_state=zclip.state_dict(),
                )
                if not _state_flag("reaped"):
                    last_committed_step = final_step
            except Exception as final_up_exc:
                stop_hb.set()
                hb_thread.join(timeout=5.0)
                if not finish_attempted and not _state_flag("reaped"):
                    final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
                    try:
                        finish_attempted = True
                        _safe_finish(
                            {
                                "job_id": job_id,
                                "backend": backend,
                                "worker_instance_id": worker_instance_id,
                                "outcome": "failed",
                                "elapsed_sec": final_elapsed,
                                "cumulative_elapsed_sec": cum_sec,
                                "cost_cents": final_cents,
                                "error": f"Final checkpoint upload failed: {_format_exc_error(final_up_exc)}",
                                **_job_meta_fields(),
                            }
                        )
                    except Exception as finish_exc:
                        print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
                raise

        if _state_flag("reaped"):
            print(f"[AI-HUB] Worker reaped (409) before eval for {job_id}, aborting.")
            return

        if _is_signaled() or _state_flag("preempt"):
            remote_act = str(_state_flag("remote_action") or "continue")
            pre_reason = str(_state_flag("preempt_reason") or "") or sig_reason[0]
            if pre_reason.startswith(("zero_step_timeout_", "hb_outage_")) or remote_act == "abort":
                outcome = "failed"
            elif remote_act == "monthly_budget_cap":
                outcome = "paused"
            elif remote_act in ("cancelled", "paused", "pruned"):
                outcome = remote_act
            else:
                outcome = "preempted"
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
            fp_pre: dict[str, Any] = {
                "job_id": job_id,
                "backend": backend,
                "worker_instance_id": worker_instance_id,
                "outcome": outcome,
                "elapsed_sec": final_elapsed,
                "cumulative_elapsed_sec": cum_sec,
                "cost_cents": final_cents,
                "error": pre_reason or outcome,
            }
            if outcome == "failed":
                fp_pre.update(_job_meta_fields())
            finish_attempted = True
            _safe_finish(fp_pre)
            clean_exit = remote_act not in ("cancelled", "pruned")
            return

        eval_score = eval_fn(config) if eval_fn is not None else None
        if _state_flag("reaped"):
            print(f"[AI-HUB] Worker reaped (409) during eval for {job_id}, aborting.")
            return

        stop_hb.set()
        hb_thread.join(timeout=5.0)
        final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
        if _is_signaled() or _state_flag("preempt"):
            remote_act = str(_state_flag("remote_action") or "continue")
            pre_reason = str(_state_flag("preempt_reason") or "") or sig_reason[0]
            if pre_reason.startswith(("zero_step_timeout_", "hb_outage_")) or remote_act == "abort":
                outcome = "failed"
            elif remote_act == "monthly_budget_cap":
                outcome = "paused"
            elif remote_act in ("cancelled", "paused", "pruned"):
                outcome = remote_act
            else:
                outcome = "preempted"
        else:
            outcome = "completed"
            pre_reason = ""
        finish_payload = {
            "job_id": job_id,
            "backend": backend,
            "worker_instance_id": worker_instance_id,
            "outcome": outcome,
            "elapsed_sec": final_elapsed,
            "cumulative_elapsed_sec": cum_sec,
            "cost_cents": final_cents,
        }
        if outcome == "completed":
            clean_eval_score = _sanitize_score(eval_score, "eval_score")
            if clean_eval_score is not None:
                finish_payload["eval_score"] = clean_eval_score
        else:
            finish_payload["error"] = pre_reason or outcome
            if outcome == "failed":
                finish_payload.update(_job_meta_fields())
        finish_attempted = True
        _safe_finish(finish_payload)
        clean_exit = True
    except BaseException as exc:
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        if not finish_attempted and not _state_flag("reaped"):
            final_elapsed, cum_sec, final_cents = _consume_elapsed_and_cost()
            exc_outcome = _compute_exc_outcome(exc)
            try:
                finish_attempted = True
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": exc_outcome,
                        "elapsed_sec": final_elapsed,
                        "cumulative_elapsed_sec": cum_sec,
                        "cost_cents": final_cents,
                        "error": _format_exc_error(exc),
                        **_job_meta_fields(),
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise
    finally:
        cancel_hard_kill.set()
        finish_started.set()
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        _restore_signals()
        wait_uploader = clean_exit and not timed_out_upload
        uploader.shutdown(wait=wait_uploader, cancel_futures=(not wait_uploader))
        if not wait_uploader:
            _detach_executor_threads(uploader)
        if not keep_ckpt_dir and not timed_out_upload and not _state_flag("upload_failed"):
            _rmtree_force(ckpt_dir)
