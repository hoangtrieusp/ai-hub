# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest


def test_train_local_uses_job_id_kwarg() -> None:
    src = Path("train_local.py").read_text(encoding="utf-8")
    assert "job_id=args.job_id" in src
    assert "target_job_id=" not in src


def test_auto_research_wave4_no_silent_fallback_and_mup_guard() -> None:
    from engines.auto_research import auto_promote_from_status, mup_transfer_config

    prescaled = mup_transfer_config({"lr": 1e-4, "mup_lr_prescaled": True}, 1024, 2048, "m2")
    assert prescaled["lr"] == 1e-4

    def _fake_hub(path: str, method: str = "GET", payload: dict | None = None) -> dict:
        if path.startswith("/export"):
            return {
                "rows": [
                    {
                        "job_id": "st1-t1",
                        "study_id": "st1",
                        "stage": "proxy_search",
                        "status": "completed",
                        "best_val_loss": 0.5,
                        "eval_score": 0.9,
                        "config_json": None,
                    }
                ]
            }
        return {"job": {"job_id": "st1-t1", "config_json": None}}

    with patch("engines.auto_research._hub_req", side_effect=_fake_hub):
        with pytest.raises(RuntimeError, match="Missing config_json"):
            auto_promote_from_status("proj", "st1", 1024, 2048, "target-m")


def test_dispatch_wave4_validation_and_env_stripping() -> None:
    import dispatch

    with pytest.raises(ValueError):
        dispatch.trigger_modal("modal_h100", "llm")
    with pytest.raises(ValueError):
        dispatch.trigger_modal("modal_l4", "bogus_engine")

    with patch.dict(
        "os.environ",
        {
            "AI_HUB_ADMIN_TOKEN": "adm",
            "AI_HUB_WORKER_TOKEN": "wrk",
            "ALERT_WEBHOOK_SECRET": "whs",
            "ALERT_WEBHOOK_URL": "https://example.invalid",
            "KEEP_ME": "yes",
        },
    ):
        ext_env = dispatch.clean_subprocess_env(strip_worker_secrets=True)
        assert "AI_HUB_ADMIN_TOKEN" not in ext_env
        assert "AI_HUB_WORKER_TOKEN" not in ext_env
        assert "ALERT_WEBHOOK_SECRET" not in ext_env
        assert "ALERT_WEBHOOK_URL" not in ext_env
        assert ext_env["KEEP_ME"] == "yes"


def test_worker_wrapper_preserves_local_ckpt_on_upload_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from worker_wrapper import run_resilient_job

    monkeypatch.setenv("AI_HUB_URL", "https://hub.example.internal")
    monkeypatch.setenv("AI_HUB_WORKER_TOKEN", "w-tok")
    monkeypatch.setenv("CKPT_TMP_DIR", str(tmp_path))

    claim = {
        "job": {
            "job_id": "job-keep",
            "stage": "train",
            "config_json": json.dumps({"global_batch_size": 2, "seq_len": 8}),
            "max_steps": 1,
        },
        "latest_checkpoint": None,
    }

    def _router(path: str, payload: dict, max_retries: int = 3) -> dict:
        if path == "/jobs/claim":
            return claim
        if path == "/jobs/heartbeat":
            return {"action": "continue"}
        return {"ok": True}

    def _save(p: Path, step: int) -> None:
        p.write_bytes(b"weights")
        Path(f"{p}.opt.pt").write_bytes(b"opt")

    def _fail_upload(p: Path, key: str) -> str:
        raise RuntimeError("hf 503")

    with patch("worker_wrapper.HubClient.post", side_effect=_router):
        with pytest.raises(RuntimeError, match="hf 503"):
            run_resilient_job(
                backend="modal_l4",
                worker_instance_id="w-keep",
                train_step_fn=lambda cfg, step, idxs: (0.2, 0.1),
                save_ckpt_fn=_save,
                upload_ckpt_fn=_fail_upload,
                dataset_len=10,
                ckpt_every_steps=1,
            )

    assert (tmp_path / "job-keep" / "step_1.safetensors").exists()
    assert (tmp_path / "job-keep" / "step_1.safetensors.opt.pt").exists()


def test_cloudflare_schema_and_worker_wave4_invariants() -> None:
    schema_sql = Path("cloudflare/schema.sql").read_text(encoding="utf-8")
    conn = sqlite3.connect(":memory:")
    conn.executescript(schema_sql)
    idx_names = {r[1] for r in conn.execute("PRAGMA index_list('checkpoints')").fetchall()}
    ace_idx = {r[1] for r in conn.execute("PRAGMA index_list('ace_memory')").fetchall()}
    conn.close()
    assert "idx_ckpt_storage_uri" in idx_names
    assert "idx_ace_created_at" in ace_idx

    worker_ts = Path("cloudflare/worker.ts").read_text(encoding="utf-8")
    assert "tier NOT IN ('deleting', 'deleted')" in worker_ts
    assert "LIMIT 5 OFFSET 2" in worker_ts
    assert "Strict-Transport-Security" in worker_ts

    bridge = Path("apps_script_bridge.gs").read_text(encoding="utf-8")
    assert "Utilities.computeDigest" in bridge
    assert "getRemainingDailyQuota" in bridge
    assert "tryLock(3000)" in bridge
