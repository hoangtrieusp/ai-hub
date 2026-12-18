# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_vision_worker_step_regex_all_pytorch_formats() -> None:
    from engines.vision_worker import _parse_step_from_line

    for line, expected in (
        ("Epoch 1: loss=0.432 lr=1e-4", 1),
        ("Epoch [1/50] loss=0.45", 1),
        ("Epoch 1 | loss: 0.54", 1),
        ("Epoch 1 - loss: 0.54", 1),
        ("Step 100: loss=0.21", 100),
        ("Step 100; loss=0.21", 100),
        ("Iteration 5: done", 5),
    ):
        assert _parse_step_from_line(line) == expected, f"Failed to parse: {line!r}"

    assert _parse_step_from_line("Step 1: loading dataset...") is None
    assert _parse_step_from_line("downloading file.zip...") is None


def test_worker_wrapper_bound_ckpt_id_under_64_chars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from worker_wrapper import run_resilient_job

    long_job = "a" * 64
    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))
    ckpts: list[str] = []

    def _router(path: str, payload: dict, max_retries: int = 3) -> dict:
        if path == "/jobs/claim":
            return {
                "job": {
                    "job_id": long_job,
                    "stage": "train",
                    "config_json": json.dumps({"global_batch_size": 2, "seq_len": 8}),
                    "max_steps": 1,
                },
                "latest_checkpoint": None,
            }
        if path == "/checkpoints":
            ckpts.append(payload["ckpt_id"])
        if path == "/jobs/heartbeat":
            return {"action": "continue"}
        return {"ok": True}

    with patch("worker_wrapper.HubClient.post", side_effect=_router):
        run_resilient_job(
            backend="modal_l4",
            worker_instance_id="w-long",
            train_step_fn=lambda cfg, step, idxs: (0.2, 0.1),
            save_ckpt_fn=lambda p, step: p.write_bytes(b"ok"),
            upload_ckpt_fn=lambda p, key: f"hf://r/{key}",
            dataset_len=10,
            ckpt_every_steps=1,
        )
    assert len(ckpts) == 1
    assert len(ckpts[0]) <= 64
    assert ckpts[0].endswith("-s1")


def test_data_factory_effective_rollouts_keep_rule(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from engines import data_factory

    calls = iter([RuntimeError("503"), RuntimeError("503"), ("\\boxed{42}", "p1")])

    def _fake_gen(_prompt: str) -> tuple[str, str]:
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    with patch.object(data_factory, "generate_with_free_cascade", side_effect=_fake_gen):
        res = data_factory._curate_one({"prompt": "6*7?", "gold": "42", "task": "math"}, rollouts_per_item=3)
    assert res is not None
    assert res["pass_rate"] == 1.0


def test_auto_research_empty_study_id_fallback() -> None:
    from engines.auto_research import auto_promote_from_status

    def _fake_hub(path: str, method: str = "GET", payload: dict | None = None) -> dict:
        if path.startswith("/export"):
            return {
                "rows": [
                    {
                        "job_id": "mystudy-t1",
                        "study_id": "",
                        "stage": "proxy_search",
                        "status": "completed",
                        "best_val_loss": 0.4,
                        "eval_score": 0.85,
                        "config_json": json.dumps({"lr": 1e-4, "model_id": "m1"}),
                    }
                ]
            }
        if path.startswith("/jobs/mystudy-promoted"):
            return {"job": {"job_id": "mystudy-promoted", "status": "queued"}}
        return {"status": "ok"}

    with patch("engines.auto_research._hub_req", side_effect=_fake_hub):
        res = auto_promote_from_status("proj", "mystudy", 1024, 2048, "target-m")
    assert res["status"] == "already_promoted"


def test_wave5_worker_ts_and_bridge_invariants() -> None:
    worker_ts = Path("cloudflare/worker.ts").read_text(encoding="utf-8")
    assert "Quota Reserved" in worker_ts
    assert "ORDER BY step DESC, created_at DESC, ckpt_id DESC LIMIT 1" in worker_ts
    assert "tier = 'deleting' AND created_at < unixepoch() - 600" in worker_ts
    assert "LIMIT 100" in worker_ts

    bridge = Path("apps_script_bridge.gs").read_text(encoding="utf-8")
    assert "checkTriggerSetup" in bridge
    assert "120" in bridge

    dispatch_src = Path("dispatch.py").read_text(encoding="utf-8")
    assert 'job.get("status") == "preempted"' in dispatch_src
    assert 'cfg.get("engine") or "llm"' in dispatch_src
