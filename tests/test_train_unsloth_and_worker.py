# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import time
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from engines.train_unsloth import UnslothQLoRATrainer
from worker_wrapper import (
    FeistelDataCursor,
    HubClient,
    ZClipGuard,
    _parse_min_vram_gb,
    _should_abort_zero_step,
    estimate_cost_cents,
    parse_wall_seconds,
    run_resilient_job,
    sha256_file,
    validate_worker_env,
)
def test_feistel_cursor_edge_cases() -> None:
    with pytest.raises(ValueError):
        FeistelDataCursor(0)
    with pytest.raises(ValueError):
        FeistelDataCursor(-5)

    c1 = FeistelDataCursor(1, seed=99, start_idx=7)
    assert c1.idx == 0
    assert [c1.sample_index(k) for k in range(5)] == [0, 0, 0, 0, 0]
    assert c1.next_batch_indices(3) == [0, 0, 0]

    with pytest.raises(ValueError):
        c1.next_batch_indices(0)
    with pytest.raises(ValueError):
        c1.next_batch_indices(-2)

    for n in (3, 17, 31, 65):
        c = FeistelDataCursor(n, seed=2026, start_idx=n - 1)
        mapped = [c.sample_index(i) for i in range(n)]
        assert sorted(mapped) == list(range(n))
        b = c.next_batch_indices(5)
        assert len(b) == 5
        assert all(0 <= idx < n for idx in b)


def test_zclip_guard_edge_cases() -> None:
    g = ZClipGuard(window=12, z_thresh=3.5)
    assert g.check(float("nan")) == (False, float("inf"))
    assert g.check(float("inf")) == (False, float("inf"))

    for _ in range(9):
        ok, z = g.check(1.0)
        assert ok is True
        assert z == 0.0

    ok_const, _ = g.check(1.0)
    assert ok_const is True
    ok_jump, z_jump = g.check(2.0)
    assert ok_jump is False
    assert z_jump > 3.5
def test_env_helpers_and_cost_estimation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("AI_HUB_URL", raising=False)
    monkeypatch.delenv("AI_HUB_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_CKPT_REPO", raising=False)
    with pytest.raises(RuntimeError, match="Missing or empty"):
        validate_worker_env()

    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "tok")
    monkeypatch.setenv("HF_TOKEN", "hf_tok")
    monkeypatch.setenv("HF_CKPT_REPO", "org/repo")
    validate_worker_env()

    monkeypatch.delenv("MAX_WALL_SECONDS", raising=False)
    assert parse_wall_seconds(1200) == 1200
    monkeypatch.setenv("MAX_WALL_SECONDS", "0")
    with pytest.raises(ValueError):
        parse_wall_seconds(1200)
    monkeypatch.setenv("MAX_WALL_SECONDS", "abc")
    with pytest.raises(ValueError):
        parse_wall_seconds(1200)

    monkeypatch.delenv("LOCAL_MIN_VRAM_GB", raising=False)
    assert _parse_min_vram_gb(5.5) == 5.5
    monkeypatch.setenv("LOCAL_MIN_VRAM_GB", "-1")
    with pytest.raises(ValueError):
        _parse_min_vram_gb(5.5)

    assert _should_abort_zero_step(0, 10.0, 5.0) is True
    assert _should_abort_zero_step(1, 10.0, 5.0) is False
    assert estimate_cost_cents("local_4060", 3600) == 0
    assert estimate_cost_cents("modal_l4", 100) == math.ceil(0.00022 * 100 * 100)

    sample = tmp_path / "blob.bin"
    sample.write_bytes(b"hello-world")
    assert len(sha256_file(sample)) == 64


def test_hub_client_and_retries() -> None:
    with pytest.raises(ValueError):
        HubClient("https://", "tok")

    client = HubClient("https://hub.example.internal", "tok")

    class _Resp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._raw = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    attempts = [0]

    def _flaky_urlopen(req: Any, timeout: float = 20) -> _Resp:
        attempts[0] += 1
        if attempts[0] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, None)
        if attempts[0] == 2:
            raise TimeoutError("timed out")
        return _Resp({"ok": True})

    with patch("urllib.request.urlopen", side_effect=_flaky_urlopen), patch("time.sleep"):
        assert client.post("/jobs/heartbeat", {"x": 1}, max_retries=3) == {"ok": True}
    assert attempts[0] == 3
def _make_hub_router(claim_payload: dict[str, Any], recorded: list[tuple[str, dict[str, Any]]]):
    def _router(path: str, payload: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        recorded.append((path, payload))
        if path == "/jobs/claim":
            return claim_payload
        if path == "/jobs/heartbeat":
            return {"action": "continue"}
        return {"ok": True}

    return _router


def test_run_resilient_job_guards_and_async_ckpt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))

    recorded: list[tuple[str, dict[str, Any]]] = []
    with patch("worker_wrapper.HubClient.post", side_effect=_make_hub_router({"job": None, "reason": "queue_empty"}, recorded)):
        run_resilient_job(
            backend="modal_l4",
            worker_instance_id="w1",
            train_step_fn=lambda *a: (0.1, 0.2),
            save_ckpt_fn=lambda *a: None,
            upload_ckpt_fn=lambda *a: "hf://x",
        )
    assert [p for p, _ in recorded] == ["/jobs/claim"]

    recorded.clear()
    escape_claim = {"job": {"job_id": "../outside", "stage": "train", "config_json": "{}", "max_steps": 2}}
    with patch("worker_wrapper.HubClient.post", side_effect=_make_hub_router(escape_claim, recorded)):
        with pytest.raises(ValueError, match="Invalid job_id path"):
            run_resilient_job(
                backend="modal_l4",
                worker_instance_id="w1",
                train_step_fn=lambda *a: (0.1, 0.2),
                save_ckpt_fn=lambda *a: None,
                upload_ckpt_fn=lambda *a: "hf://x",
            )
    assert any(p == "/jobs/finish" and pl["outcome"] == "failed" for p, pl in recorded)

    recorded.clear()
    claim = {
        "job": {
            "job_id": "job-ok",
            "stage": "train",
            "config_json": json.dumps({"global_batch_size": 4, "seq_len": 16, "lr": 1e-4}),
            "max_steps": 4,
        },
        "latest_checkpoint": None,
    }
    saved_steps: list[int] = []
    with patch("worker_wrapper.HubClient.post", side_effect=_make_hub_router(claim, recorded)):
        run_resilient_job(
            backend="modal_l4",
            worker_instance_id="w-ok",
            train_step_fn=lambda cfg, step, idxs: (0.5, 0.2),
            save_ckpt_fn=lambda path, step: (saved_steps.append(step), path.write_bytes(f"c-{step}".encode()))[1],
            upload_ckpt_fn=lambda local_path, remote_key: f"hf://repo/{remote_key}",
            eval_fn=lambda cfg: 0.9123,
            dataset_len=20,
            ckpt_every_steps=2,
        )
    assert saved_steps == [2, 4]
    assert [pl["step"] for p, pl in recorded if p == "/checkpoints"] == [2, 4]
    finishes = [pl for p, pl in recorded if p == "/jobs/finish"]
    assert len(finishes) == 1 and finishes[0]["outcome"] == "completed" and finishes[0]["eval_score"] == 0.9123


def test_run_resilient_job_upload_timeout_and_trainer_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))

    recorded: list[tuple[str, dict[str, Any]]] = []
    claim = {
        "job": {"job_id": "job-slow", "stage": "train", "config_json": json.dumps({"global_batch_size": 2, "seq_len": 8}), "max_steps": 2},
        "latest_checkpoint": None,
    }
    with patch("worker_wrapper.HubClient.post", side_effect=_make_hub_router(claim, recorded)):
        with pytest.raises(TimeoutError):
            run_resilient_job(
                backend="modal_l4",
                worker_instance_id="w-slow",
                train_step_fn=lambda cfg, step, idxs: (0.4, 0.1),
                save_ckpt_fn=lambda path, step: path.write_bytes(b"slow"),
                upload_ckpt_fn=lambda local_path, remote_key: (time.sleep(0.25), f"hf://repo/{remote_key}")[1],
                dataset_len=10,
                ckpt_every_steps=2,
                upload_timeout_s=0.01,
            )
    assert (tmp_path / "job-slow").exists()

    trainer = UnslothQLoRATrainer()
    with pytest.raises(FileNotFoundError):
        trainer.prepare({"dataset_path": str(tmp_path / "missing.jsonl")})
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        trainer.prepare({"dataset_path": str(empty)})
    valid = tmp_path / "train.jsonl"
    valid.write_text('{"text": "hi"}\n', encoding="utf-8")
    assert trainer.prepare({"dataset_path": str(valid)}) == 1

    monkeypatch.setenv("HF_CKPT_REPO", "org/ckpt-repo")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    dst = tmp_path / "out.safetensors"
    for bad_rel in ("", "/abs.safetensors", "../escape.safetensors"):
        with pytest.raises(RuntimeError, match="Invalid checkpoint relative path"):
            trainer.load_ckpt(f"hf://org/ckpt-repo/{bad_rel}", "0" * 64, dst)
def test_load_ckpt_opt_sidecar_and_409_reaped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import types

    monkeypatch.setenv("HF_CKPT_REPO", "org/ckpt-repo")
    monkeypatch.setenv("HF_TOKEN", "hf_test")

    ckpt_file = tmp_path / "step_2.safetensors"
    ckpt_file.write_bytes(b"weights-bytes")
    opt_file = tmp_path / "step_2.safetensors.opt.pt"
    opt_file.write_bytes(b"opt-state-bytes")

    real_ckpt_sha = sha256_file(ckpt_file)
    real_opt_sha = sha256_file(opt_file)

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "pt", device: str = "cpu") -> None:
            self._path = path

        def __enter__(self) -> "_FakeSafeOpen":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def metadata(self) -> dict[str, str]:
            return {"opt_sha256": real_opt_sha}

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors.safe_open = _FakeSafeOpen  # type: ignore[attr-defined]
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.load_file = lambda path: {"lora_a": path}  # type: ignore[attr-defined]

    applied_opts: list[Path] = []
    loaded_states: list[dict[str, Any]] = []

    class _DummyModel:
        def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
            loaded_states.append({"state": state, "strict": strict})

    trainer = UnslothQLoRATrainer()
    trainer.initialized = True
    trainer.model = _DummyModel()
    trainer.optimizer = object()
    trainer._apply_opt_state = lambda p: applied_opts.append(p)  # type: ignore[method-assign]

    def _fake_download(repo_id: str, filename: str, repo_type: str = "model", token: str | None = None) -> str:
        return str(opt_file) if filename.endswith(".opt.pt") else str(ckpt_file)

    with (
        patch.dict("sys.modules", {"safetensors": fake_safetensors, "safetensors.torch": fake_st_torch}),
        patch("engines.train_unsloth.hf_hub_download", side_effect=_fake_download),
    ):
        trainer.load_ckpt("hf://org/ckpt-repo/step_2.safetensors", real_ckpt_sha, tmp_path / "dst.safetensors")

    assert len(loaded_states) == 1
    assert loaded_states[0]["strict"] is False
    assert applied_opts == [opt_file]

    # When sidecar SHA-256 mismatches, load_ckpt must fail closed
    with (
        patch.dict("sys.modules", {"safetensors": fake_safetensors, "safetensors.torch": fake_st_torch}),
        patch("engines.train_unsloth.hf_hub_download", side_effect=_fake_download),
    ):
        _FakeSafeOpen.metadata = lambda self: {"opt_sha256": "0" * 64}  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            trainer.load_ckpt("hf://org/ckpt-repo/step_2.safetensors", real_ckpt_sha, tmp_path / "dst2.safetensors")

    # HTTP 409 during /checkpoints commit marks job reaped and aborts without calling /jobs/finish
    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))

    recorded: list[tuple[str, dict[str, Any]]] = []
    claim = {
        "job": {
            "job_id": "job-409",
            "stage": "train",
            "config_json": json.dumps({"global_batch_size": 2, "seq_len": 8}),
            "max_steps": 4,
        },
        "latest_checkpoint": None,
    }

    def _router_409(path: str, payload: dict[str, Any], max_retries: int = 3) -> dict[str, Any]:
        recorded.append((path, payload))
        if path == "/jobs/claim":
            return claim
        if path == "/jobs/heartbeat":
            return {"action": "continue"}
        if path == "/checkpoints":
            raise urllib.error.HTTPError("https://hub.example.internal/checkpoints", 409, "Conflict", {}, None)
        return {"ok": True}

    with patch("worker_wrapper.HubClient.post", side_effect=_router_409):
        run_resilient_job(
            backend="modal_l4",
            worker_instance_id="w-409",
            train_step_fn=lambda cfg, step, idxs: (0.3, 0.1),
            save_ckpt_fn=lambda path, step: path.write_bytes(b"ckpt-409"),
            upload_ckpt_fn=lambda local_path, remote_key: f"hf://repo/{remote_key}",
            dataset_len=10,
            ckpt_every_steps=1,
        )

    assert [p for p, _ in recorded if p == "/checkpoints"] == ["/checkpoints"]
    assert not any(p == "/jobs/finish" for p, _ in recorded)


def test_zero_step_abort_via_hb_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import threading
    import worker_wrapper

    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))
    monkeypatch.setenv("ZERO_STEP_TIMEOUT_SEC", "5")

    recorded: list[tuple[str, dict[str, Any]]] = []
    claim = {
        "job": {
            "job_id": "job-zstep",
            "stage": "train",
            "config_json": json.dumps({"global_batch_size": 2, "seq_len": 8}),
            "max_steps": 2,
        },
        "latest_checkpoint": None,
    }

    hb_checked = threading.Event()
    orig_wait = threading.Event.wait
    orig_monotonic = time.monotonic
    base_ts = orig_monotonic()
    wait_calls = [0]
    abort_args: list[tuple[Any, ...]] = []
    real_abort_fn = worker_wrapper._should_abort_zero_step

    def _fake_wait(self: threading.Event, timeout: float | None = None) -> bool:
        if timeout == 60:
            wait_calls[0] += 1
            return wait_calls[0] > 1
        return orig_wait(self, timeout=timeout)

    def _fake_monotonic() -> float:
        return base_ts + (10.0 if wait_calls[0] >= 1 else 0.0)

    def _spy_abort(*args: Any, **kwargs: Any) -> bool:
        abort_args.append(args)
        try:
            return real_abort_fn(*args, **kwargs)
        finally:
            hb_checked.set()

    def _slow_step(cfg: dict[str, Any], step: int, idxs: list[int]) -> tuple[float, float]:
        hb_checked.wait(timeout=1.0)
        return (0.5, 0.2)

    with (
        patch("worker_wrapper.HubClient.post", side_effect=_make_hub_router(claim, recorded)),
        patch.object(threading.Event, "wait", _fake_wait),
        patch("worker_wrapper.time.monotonic", side_effect=_fake_monotonic),
        patch("worker_wrapper._should_abort_zero_step", side_effect=_spy_abort),
    ):
        run_resilient_job(
            backend="modal_l4",
            worker_instance_id="w-zstep",
            train_step_fn=_slow_step,
            save_ckpt_fn=lambda path, step: path.write_bytes(b"ckpt"),
            upload_ckpt_fn=lambda local_path, remote_key: f"hf://repo/{remote_key}",
            dataset_len=10,
            ckpt_every_steps=1,
        )

    assert len(abort_args) >= 1, "_should_abort_zero_step was never called by _hb_loop"
    cur_step_arg, elapsed_arg, timeout_arg = abort_args[0]
    assert cur_step_arg == 0 and elapsed_arg >= 5.0 and timeout_arg == 5, (
        f"Expected (current_step=0, elapsed_sec>=5.0, timeout_sec=5), got {abort_args[0]!r}"
    )
    finishes = [pl for p, pl in recorded if p == "/jobs/finish"]
    assert len(finishes) == 1
    assert finishes[0]["outcome"] == "preempted"
    assert finishes[0]["error"] == "zero_step_timeout_5s"
