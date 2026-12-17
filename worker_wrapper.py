# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import random
import shutil
import sys
import tempfile
import signal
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


class FeistelDataCursor:

    def __init__(self, dataset_len: int, seed: int = 42, start_idx: int = 0) -> None:
        if dataset_len <= 0:
            raise ValueError("dataset_len must be > 0")
        self.n = dataset_len
        self.seed = seed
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
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        out = [self.sample_index((self.idx + i) % self.n) for i in range(batch_size)]
        self.idx = (self.idx + batch_size) % self.n
        return out


class ZClipGuard:
    def __init__(self, window: int = 50, z_thresh: float = 3.5) -> None:
        self.history: deque[float] = deque(maxlen=window)
        self.z_thresh = z_thresh

    def check(self, grad_norm: float) -> tuple[bool, float]:
        if not math.isfinite(grad_norm):
            return False, float("inf")
        if len(self.history) < 10:
            self.history.append(grad_norm)
            return True, 0.0
        mean = sum(self.history) / len(self.history)
        var = sum((x - mean) ** 2 for x in self.history) / len(self.history)
        std = max(math.sqrt(var), 1e-6)
        z = (grad_norm - mean) / std
        if z > self.z_thresh:
            return False, z
        self.history.append(grad_norm)
        return True, z


class HubClient:
    def __init__(self, base_url: str, token: str) -> None:
        parsed = urllib.parse.urlparse(base_url)
        is_local = (
            parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "localhost")
            and parsed.username is None
            and parsed.password is None
        )
        is_https = parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None and parsed.password is None
        if not (is_https or is_local):
            raise ValueError("AI_HUB_URL must use https://")
        self.base_url = base_url.rstrip("/")
        self.token = token

    def post(self, path: str, payload: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        last_exc: Exception | None = None
        for attempt in range(max(1, max_retries)):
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
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as he:
                last_exc = he
                if he.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.6))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as ne:
                last_exc = ne
                if attempt + 1 < max_retries:
                    time.sleep((2 ** attempt) + random.uniform(0.1, 0.6))
                    continue
                raise
        raise RuntimeError(f"Hub POST {path} failed: {last_exc}")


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
    is_local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost")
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




def _should_abort_zero_step(current_step: int, elapsed_sec: float, timeout_sec: float) -> bool:
    return timeout_sec > 0 and current_step <= 0 and elapsed_sec >= timeout_sec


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


def estimate_cost_cents(backend: str, elapsed_sec: float) -> int:
    rates_per_sec = {
        "modal_l4": 0.00022,
        "modal_a100": 0.00064,
    }
    rate = rates_per_sec.get(backend, 0.0)
    return int(math.ceil(rate * elapsed_sec * 100)) if rate > 0 else 0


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
    dataset_len: int = 1000,
    dataset_sha256: str = "",
    max_wall_seconds: int = 39600,
    ckpt_every_steps: int = 200,
    upload_timeout_s: float = 300.0,
) -> None:
    is_master = os.environ.get("RANK", "0") == "0"
    if backend == "local_4060":
        check_local_vram_gb(_parse_min_vram_gb(5.5))

    hub = HubClient(os.environ["AI_HUB_URL"], os.environ["AI_HUB_WORKER_TOKEN"])
    if not is_master:
        return

    worker_instance_id = f"{worker_instance_id[:44]}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    claim_payload: dict[str, Any] = {"backend": backend, "worker_instance_id": worker_instance_id}
    if job_id:
        claim_payload["job_id"] = job_id
    claim = hub.post("/jobs/claim", claim_payload, max_retries=2 if job_id else 1)
    job = claim.get("job")
    if not job:
        print(f"[AI-HUB] No runnable job for {backend}: {claim.get('reason')}")
        return

    job_id = job["job_id"]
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
                    "cost_cents": 0,
                    "error": f"Invalid config_json: {cfg_exc}",
                },
            )
        except Exception as finish_exc:
            print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise
    latest_ckpt = claim.get("latest_checkpoint")
    start_step = int(latest_ckpt["step"]) if latest_ckpt else 0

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
        "last_hb_ts": time.monotonic(),
        "started_ts": time.monotonic(),
    }
    stop_hb = threading.Event()
    last_hb_tokens = [0]

    prev_sigterm = None
    prev_sigint = None
    is_main = threading.current_thread() is threading.main_thread()
    sig_event = threading.Event()
    sig_reason = [""]

    def _handle_signal(signum: int, _frame: Any) -> None:
        sig_reason[0] = f"signal_{signum}"
        sig_event.set()
    if is_main:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigbreak = signal.getsignal(signal.SIGBREAK) if hasattr(signal, "SIGBREAK") else None
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _handle_signal)

    def _sample_vram_mb() -> int | None:
        try:
            import torch
            if torch.cuda.is_available():
                return int(torch.cuda.max_memory_allocated() // (1024 * 1024))
        except Exception:
            pass
        return None

    def _elapsed_since_hb() -> int:
        with state_lock:
            now = time.monotonic()
            elapsed = max(0, int(now - state["last_hb_ts"]))
            state["last_hb_ts"] = now
            return elapsed

    def _hb_loop() -> None:
        while not stop_hb.wait(60):
            with state_lock:
                now = time.monotonic()
                elapsed = max(1, int(now - state["last_hb_ts"]))
                started_ts = state["started_ts"]
                cur_step = state["step"]
                cur_loss = state["loss"]
                cur_gnorm = state["gnorm"]
                cur_tokens = state["tokens"]
            delta_tok = max(0, cur_tokens - last_hb_tokens[0])
            raw_zto = os.environ.get("ZERO_STEP_TIMEOUT_SEC", "0").strip()
            try:
                zto_sec = int(raw_zto) if raw_zto else 0
            except ValueError:
                zto_sec = 0
            if (not stage_handlers) and _should_abort_zero_step(now - started_ts, cur_step, zto_sec):
                with state_lock:
                    state["preempt"] = True
                    state["preempt_reason"] = f"zero_step_timeout_{zto_sec}s"
                    state["remote_action"] = "abort"
                sig_event.set()
            tps = round(delta_tok / elapsed, 2) if delta_tok > 0 else None
            try:
                resp = hub.post(
                    "/jobs/heartbeat",
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "step": cur_step,
                        "elapsed_sec": elapsed,
                        "cost_cents": estimate_cost_cents(backend, elapsed),
                        "loss": cur_loss,
                        "grad_norm": cur_gnorm,
                        "lr": config.get("lr"),
                        "vram_mb": _sample_vram_mb(),
                        "tokens_per_sec": tps,
                    },
                    max_retries=2,
                )
                with state_lock:
                    state["last_hb_ts"] = now
                    last_hb_tokens[0] = cur_tokens
                action = resp.get("action", "continue")
                if action != "continue":
                    with state_lock:
                        state["remote_action"] = action
                        state["preempt"] = True
                        state["preempt_reason"] = f"remote_{action}"
            except urllib.error.HTTPError as he:
                if he.code == 409:
                    with state_lock:
                        state["remote_action"] = "abort"
                        state["reaped"] = True
                        state["preempt"] = True
                        state["preempt_reason"] = "reaped_409"
            except Exception:
                pass

    ckpt_root = Path(os.environ.get("CKPT_TMP_DIR") or (Path(tempfile.gettempdir()) / "ai_hub_ckpts")).resolve()
    ckpt_dir = (ckpt_root / job_id).resolve()
    if ckpt_dir == ckpt_root or not ckpt_dir.is_relative_to(ckpt_root):
        if is_main:
            if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
                signal.signal(signal.SIGBREAK, prev_sigbreak)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
        try:
            hub.post(
                "/jobs/finish",
                {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": "failed",
                    "elapsed_sec": 0,
                    "cost_cents": 0,
                    "error": f"Invalid job_id path: {job_id}",
                },
            )
        except Exception as finish_exc:
            print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise ValueError(f"Invalid job_id path: {job_id}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    hb_thread.start()

    def _state_flag(key: str) -> Any:
        with state_lock:
            return state[key]

    def _safe_finish(payload: dict[str, Any]) -> None:
        try:
            hub.post("/jobs/finish", payload)
        except urllib.error.HTTPError as he:
            if he.code == 409:
                with state_lock:
                    state["reaped"] = True
                return
            raise

    if stage_handlers and stage in stage_handlers:
        try:
            stage_score = stage_handlers[stage](config)
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not _state_flag("reaped"):
                final_elapsed = _elapsed_since_hb()
                stage_outcome = "preempted" if (sig_event.is_set() or _state_flag("preempt")) else "completed"
                fp: dict[str, Any] = {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": stage_outcome,
                    "elapsed_sec": final_elapsed,
                    "cost_cents": estimate_cost_cents(backend, final_elapsed),
                }
                if stage_outcome == "completed" and stage_score is not None and math.isfinite(stage_score):
                    fp["eval_score"] = stage_score
                _safe_finish(fp)
        except BaseException as exc:
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if not _state_flag("reaped"):
                final_elapsed = _elapsed_since_hb()
                out_st = "preempted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
                try:
                    _safe_finish(
                        {
                            "job_id": job_id,
                            "backend": backend,
                            "worker_instance_id": worker_instance_id,
                            "outcome": out_st,
                            "elapsed_sec": final_elapsed,
                            "cost_cents": estimate_cost_cents(backend, final_elapsed),
                            "error": str(exc) or type(exc).__name__,
                        }
                    )
                except Exception as finish_exc:
                    print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
            raise
        finally:
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            if is_main:
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        return

    try:
        if stage not in ("train", "proxy_search"):
            raise ValueError(f"Unsupported stage for training worker: {stage}")
        max_steps = int(job["max_steps"])
        batch_size = int(config.get("global_batch_size", 16))
        seq_len = int(config.get("seq_len", 1024))
        if init_fn is not None:
            resolved_len = int(init_fn(config))
            if resolved_len > 0:
                dataset_len = resolved_len

        cursor_seed = int(latest_ckpt["data_cursor_seed"]) if latest_ckpt else int(config.get("seed", 42))
        if latest_ckpt and latest_ckpt.get("dataset_len") == dataset_len:
            cursor_idx = int(latest_ckpt["data_cursor_idx"])
        else:
            cursor_idx = 0

        if latest_ckpt:
            if load_ckpt_fn is None:
                raise ValueError("latest_checkpoint present but load_ckpt_fn is None")
            resume_path = ckpt_dir / f"resume_{start_step}.safetensors"
            load_ckpt_fn(latest_ckpt["storage_uri"], latest_ckpt["sha256"], resume_path)
            resume_path.unlink(missing_ok=True)
    except BaseException as init_exc:
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        if is_main:
            if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
                signal.signal(signal.SIGBREAK, prev_sigbreak)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
        if not _state_flag("reaped"):
            out_st = "preempted" if isinstance(init_exc, (KeyboardInterrupt, SystemExit)) else "failed"
            try:
                final_elapsed = _elapsed_since_hb()
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": out_st,
                        "elapsed_sec": final_elapsed,
                        "cost_cents": estimate_cost_cents(backend, final_elapsed),
                        "error": str(init_exc) or type(init_exc).__name__,
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        raise

    cursor = FeistelDataCursor(dataset_len=dataset_len, seed=cursor_seed, start_idx=cursor_idx)
    zclip = ZClipGuard()

    uploader = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending_future: concurrent.futures.Future[Any] | None = None
    in_flight_step: int | None = None
    last_committed_step = start_step

    def _upload_and_commit(local_path: Path, cur_step: int, val_loss: float | None, gnorm: float | None, c_idx: int) -> None:
        try:
            digest = sha256_file(local_path)
            size_bytes = local_path.stat().st_size
            remote_uri = upload_ckpt_fn(local_path, f"{job_id}/step_{cur_step}.safetensors")
            hub.post(
                "/checkpoints",
                {
                    "ckpt_id": f"{job_id}-s{cur_step}",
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
                },
            )
        except urllib.error.HTTPError as he:
            if he.code == 409:
                with state_lock:
                    state["remote_action"] = "abort"
                    state["reaped"] = True
                    state["preempt"] = True
                    state["preempt_reason"] = "reaped_409"
                return
            raise
        finally:
            local_path.unlink(missing_ok=True)
            Path(f"{local_path}.opt.pt").unlink(missing_ok=True)

    start_time = time.monotonic()
    if max_steps < 1 or batch_size < 1:
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        if is_main:
            if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
                signal.signal(signal.SIGBREAK, prev_sigbreak)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
        if not _state_flag("reaped"):
            try:
                elapsed = _elapsed_since_hb()
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": "failed",
                        "elapsed_sec": elapsed,
                        "cost_cents": estimate_cost_cents(backend, elapsed),
                        "error": f"Invalid bounds: max_steps={max_steps}, batch_size={batch_size}",
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        raise ValueError(f"Invalid bounds: max_steps={max_steps}, batch_size={batch_size}")
    clean_exit = False
    timed_out_upload = False

    try:
        while _state_flag("step") < max_steps:
            if _state_flag("reaped"):
                print(f"[AI-HUB] Worker reaped (409) for {job_id}, aborting without overwrite.")
                return

            if sig_event.is_set() or _state_flag("preempt") or (time.monotonic() - start_time) >= max_wall_seconds:
                with state_lock:
                    reason = sig_reason[0] or state["preempt_reason"] or "wall_clock_cap"
                    remote_act = state["remote_action"]
                    cur_s = state["step"]
                    cur_l = state["loss"]
                    cur_g = state["gnorm"]
                if remote_act not in ("cancelled", "pruned"):
                    min_next_step = last_committed_step
                    if pending_future:
                        try:
                            pending_future.result(timeout=upload_timeout_s)
                            if in_flight_step is not None:
                                last_committed_step = in_flight_step
                                min_next_step = max(min_next_step, in_flight_step)
                        except Exception as pend_exc:
                            timed_out_upload = True
                            reason = f"{reason}; prev_upload_err={pend_exc}"
                        finally:
                            pending_future = None
                            in_flight_step = None
                    if cur_s > min_next_step and not _state_flag("reaped"):
                        try:
                            p = ckpt_dir / f"step_{cur_s}.safetensors"
                            save_ckpt_fn(p, cur_s)
                            _upload_and_commit(p, cur_s, cur_l, cur_g, cursor.idx)
                            if not _state_flag("reaped"):
                                last_committed_step = cur_s
                        except Exception as pre_exc:
                            reason = f"{reason}; ckpt_save_err={pre_exc}"
                if _state_flag("reaped"):
                    return
                outcome = remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
                stop_hb.set()
                hb_thread.join(timeout=5.0)
                final_elapsed = _elapsed_since_hb()
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": outcome,
                        "elapsed_sec": final_elapsed,
                        "cost_cents": estimate_cost_cents(backend, final_elapsed),
                        "error": reason,
                    }
                )
                clean_exit = not timed_out_upload
                return

            batch_indices = cursor.next_batch_indices(batch_size)
            loss, gnorm = train_step_fn(config, state["step"], batch_indices)
            ok, z_score = zclip.check(gnorm)
            if not ok or not math.isfinite(loss):
                raise RuntimeError(f"Guardrail trip at step {state['step']}: loss={loss}, gnorm={gnorm}, z={z_score:.2f}")

            with state_lock:
                state["loss"] = loss
                state["gnorm"] = gnorm
                state["step"] += 1
                state["tokens"] += batch_size * seq_len
                cur_step = state["step"]

            if ckpt_every_steps > 0 and cur_step % ckpt_every_steps == 0 and cur_step > last_committed_step:
                if pending_future:
                    try:
                        pending_future.result(timeout=upload_timeout_s)
                    except TimeoutError:
                        timed_out_upload = True
                        raise
                    if in_flight_step is not None:
                        last_committed_step = in_flight_step
                p = ckpt_dir / f"step_{cur_step}.safetensors"
                save_ckpt_fn(p, cur_step)
                pending_future = uploader.submit(_upload_and_commit, p, cur_step, loss, gnorm, cursor.idx)
                in_flight_step = cur_step

        if pending_future:
            try:
                pending_future.result(timeout=upload_timeout_s)
            except TimeoutError:
                timed_out_upload = True
                raise
            if in_flight_step is not None:
                last_committed_step = in_flight_step
        if _state_flag("step") > last_committed_step and not _state_flag("reaped"):
            p = ckpt_dir / f"step_{_state_flag('step')}.safetensors"
            save_ckpt_fn(p, _state_flag("step"))
            _upload_and_commit(p, _state_flag("step"), _state_flag("loss"), _state_flag("gnorm"), cursor.idx)

        if _state_flag("reaped"):
            print(f"[AI-HUB] Worker reaped (409) before eval for {job_id}, aborting.")
            return

        if sig_event.is_set() or _state_flag("preempt"):
            remote_act = _state_flag("remote_action")
            outcome = remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
            stop_hb.set()
            hb_thread.join(timeout=5.0)
            final_elapsed = _elapsed_since_hb()
            _safe_finish(
                {
                    "job_id": job_id,
                    "backend": backend,
                    "worker_instance_id": worker_instance_id,
                    "outcome": outcome,
                    "elapsed_sec": final_elapsed,
                    "cost_cents": estimate_cost_cents(backend, final_elapsed),
                    "error": sig_reason[0] or _state_flag("preempt_reason") or outcome,
                }
            )
            clean_exit = True
            return

        eval_score = eval_fn(config) if eval_fn is not None else None
        if _state_flag("reaped"):
            print(f"[AI-HUB] Worker reaped (409) during eval for {job_id}, aborting.")
            return

        stop_hb.set()
        hb_thread.join(timeout=5.0)
        final_elapsed = _elapsed_since_hb()
        if sig_event.is_set() or _state_flag("preempt"):
            remote_act = _state_flag("remote_action")
            outcome = remote_act if remote_act in ("cancelled", "paused", "pruned") else "preempted"
        else:
            outcome = "completed"
        finish_payload: dict[str, Any] = {
            "job_id": job_id,
            "backend": backend,
            "worker_instance_id": worker_instance_id,
            "outcome": outcome,
            "elapsed_sec": final_elapsed,
            "cost_cents": estimate_cost_cents(backend, final_elapsed),
        }
        if outcome == "completed" and eval_score is not None and math.isfinite(eval_score):
            finish_payload["eval_score"] = eval_score
        _safe_finish(finish_payload)
        clean_exit = True
    except BaseException as exc:
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        if not _state_flag("reaped"):
            final_elapsed = _elapsed_since_hb()
            try:
                _safe_finish(
                    {
                        "job_id": job_id,
                        "backend": backend,
                        "worker_instance_id": worker_instance_id,
                        "outcome": "preempted" if (_state_flag("preempt") or isinstance(exc, (KeyboardInterrupt, SystemExit))) else "failed",
                        "elapsed_sec": final_elapsed,
                        "cost_cents": estimate_cost_cents(backend, final_elapsed),
                        "error": str(exc),
                        "model_family": str(config.get("model_id", "unknown")),
                        "config_signature": f"bs={batch_size},lr={config.get('lr', 'na')},seq={config.get('seq_len', 'na')}",
                    }
                )
            except Exception as finish_exc:
                print(f"[AI-HUB] /jobs/finish failed for {job_id}: {finish_exc}", file=sys.stderr)
        raise
    finally:
        stop_hb.set()
        hb_thread.join(timeout=5.0)
        if is_main:
            if hasattr(signal, "SIGBREAK") and prev_sigbreak is not None:
                signal.signal(signal.SIGBREAK, prev_sigbreak)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
        uploader.shutdown(wait=clean_exit and not timed_out_upload, cancel_futures=(not clean_exit) or timed_out_upload)
        if not timed_out_upload:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
