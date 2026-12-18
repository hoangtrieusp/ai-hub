# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from pathlib import Path

import pytest

import subprocess
from unittest.mock import patch

from dispatch import _resolve_gate_eval_score, filter_jobs_by_mode, kaggle_kernel_is_idle
from engines.auto_research import _trial_rank_key, choose_optimal_backend, mup_transfer_config, mutate_hyperparams
from engines.data_factory import deduplicate_prompts, extract_boxed, verify_code, verify_math
from worker_wrapper import FeistelDataCursor, ZClipGuard


def test_feistel_bijection() -> None:
    for n in (1, 2, 7, 16, 100, 1000):
        c = FeistelDataCursor(n, seed=123)
        seen = [c.sample_index(i) for i in range(n)]
        assert len(set(seen)) == n
        assert min(seen) == 0 and max(seen) == n - 1


def test_zclip_guard() -> None:
    g = ZClipGuard(window=20, z_thresh=3.0)
    for _ in range(15):
        ok, _ = g.check(1.0)
        assert ok
    ok_spike, z = g.check(50.0)
    assert not ok_spike and z > 3.0
    ok_nan, _ = g.check(float("nan"))
    assert not ok_nan


def test_extract_boxed_and_verify_math() -> None:
    assert extract_boxed(r"Step 1... \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert verify_math(r"Answer: \boxed{42}", "42")
    assert not verify_math("", "")
    assert not verify_math("   ", "   ")


def test_verify_code_sandbox() -> None:
    assert verify_code("def add(a, b):\n    return a + b\n", "from solution import add\ndef test_a():\n    assert add(2, 3) == 5\n")
    assert not verify_code("import os\ndef add(a, b): return os.getpid()", "from solution import add\ndef test_a(): assert add(1, 2)")
    assert not verify_code("def leak(): return open('.env').read()", "from solution import leak\ndef test_l(): assert leak()")
    assert not verify_code("import posix\ndef f(): return posix.listdir('.')", "from solution import f\ndef test_f(): assert f()")
    assert not verify_code("def f(): return getattr((), '__class__')", "from solution import f\ndef test_f(): assert f()")
    assert not verify_code("def f():\n    fn = open\n    return fn('.env').read()", "from solution import f\ndef test_f(): assert f()")
    assert not verify_code("import _io\ndef f(): return _io.open('.env')", "from solution import f\ndef test_f(): assert f()")
    assert not verify_code("def f():\n    g = (x for x in range(1))\n    return g.gi_frame", "from solution import f\ndef test_f(): assert f()")


def test_deduplicate_prompts() -> None:
    items = [
        {"prompt": "Solve the linear equation two x plus four equals ten"},
        {"prompt": "Solve the linear equation two x plus four equals ten"},
        {"prompt": "Find the integral of sine squared x from zero to pi"},
    ]
    out = deduplicate_prompts(items)
    assert len(out) == 2


def test_auto_research_helpers() -> None:
    cfg = mup_transfer_config({"lr": 2e-4, "lora_r": 16}, 1536, 3072, "qwen-7b")
    assert cfg["mup_lr_prescaled"] is True
    assert math.isclose(cfg["lr"], 1e-4, rel_tol=1e-6)
    mut = mutate_hyperparams({"lr": 2e-4, "global_batch_size": 16, "seq_len": 1024}, [], seed=7)
    assert "lr" in mut and mut["lora_r"] in (8, 16, 32)
    quotas = [
        {"backend": "local_4060", "active_sessions": 0, "max_concurrent": 1},
        {"backend": "kaggle_t4", "active_sessions": 0, "max_concurrent": 1},
        {"backend": "modal_a100", "active_sessions": 0, "max_concurrent": 1},
    ]
    assert choose_optimal_backend("proxy_search", "qwen-1.5b", quotas) == "local_4060"
    assert choose_optimal_backend("train", "qwen-14b", quotas) == "modal_a100"
    g_eval = [{"eval_score": 0.8, "best_val_loss": 1.2}]
    g_no_eval = [{"eval_score": None, "best_val_loss": 0.5}]
    g_nan = [{"eval_score": float("nan"), "best_val_loss": float("nan")}]
    assert _trial_rank_key(g_eval) < _trial_rank_key(g_no_eval)
    assert _trial_rank_key(g_eval) < _trial_rank_key(g_nan)
    assert _trial_rank_key(g_no_eval) < _trial_rank_key(g_nan)


def test_dispatch_helpers() -> None:
    jobs = [
        {"job_id": "j1", "project": "nckh-1", "stage": "proxy_search"},
        {"job_id": "j2", "project": "eval-1", "stage": "eval"},
        {"job_id": "j3", "project": "prod-1", "stage": "train"},
    ]
    assert [j["job_id"] for j in filter_jobs_by_mode(jobs, "research")] == ["j1"]
    assert [j["job_id"] for j in filter_jobs_by_mode(jobs, "eval")] == ["j2"]
    assert [j["job_id"] for j in filter_jobs_by_mode(jobs, "train")] == ["j3"]
    assert _resolve_gate_eval_score({"eval_score": None, "parent_eval_score": 0.72}, {}) == 0.72
    assert _resolve_gate_eval_score({"eval_score": None}, {"winner_eval_score": 0.65}) == 0.65

    def _mk_proc(rc: int, out: str, err: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["kaggle"], rc, out, err)

    with patch("dispatch.subprocess.run", return_value=_mk_proc(1, "", "404 - Not Found")):
        assert kaggle_kernel_is_idle("user/new-kernel") is True
    with patch("dispatch.subprocess.run", return_value=_mk_proc(0, 'user/k has status "error"')):
        assert kaggle_kernel_is_idle("user/k") is True
    with patch("dispatch.subprocess.run", return_value=_mk_proc(0, 'user/k has status "running"')):
        assert kaggle_kernel_is_idle("user/k") is False
    with patch("dispatch.subprocess.run", return_value=_mk_proc(1, "", "401 - Unauthorized")):
        assert kaggle_kernel_is_idle("user/k") is False


def test_merge_soar_validation_and_lora(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from plugins.merge_soar import orthogonal_merge_safetensors

    p1 = tmp_path / "a1.safetensors"
    p2 = tmp_path / "a2.safetensors"
    out = tmp_path / "merged.safetensors"
    b1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    a1 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b2 = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    a2 = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    safetensors_torch.save_file({"layer.lora_A.weight": a1, "layer.lora_B.weight": b1}, str(p1))
    safetensors_torch.save_file({"layer.lora_A.weight": a2, "layer.lora_B.weight": b2}, str(p2))

    with pytest.raises(ValueError):
        orthogonal_merge_safetensors([p1, p2], out, weights=[float("nan"), 1.0])

    orthogonal_merge_safetensors([p1, p2], out, weights=[1.0, 1.0], trim_density=0.0)
    m0 = safetensors_torch.load_file(str(out))
    delta0 = m0["layer.lora_B.weight"] @ m0["layer.lora_A.weight"]
    assert torch.allclose(delta0, b1 @ a1, atol=1e-4)

    orthogonal_merge_safetensors([p1, p2], out, weights=[0.5, 0.5], trim_density=1.0)
    m1 = safetensors_torch.load_file(str(out))
    delta1 = m1["layer.lora_B.weight"] @ m1["layer.lora_A.weight"]
    expected = 0.5 * (b1 @ a1) + 0.5 * (b2 @ a2)
    u, s, vh = torch.linalg.svd(expected, full_matrices=False)
    rank2_expected = (u[:, :2] * s[:2]) @ vh[:2, :]
    assert torch.allclose(delta1, rank2_expected, atol=1e-4)

    orthogonal_merge_safetensors([p1, p2], out, weights=[0.0, 1.0], trim_density=1.0)
    m2 = safetensors_torch.load_file(str(out))
    delta2 = m2["layer.lora_B.weight"] @ m2["layer.lora_A.weight"]
    assert torch.allclose(delta2, b2 @ a2, atol=1e-4)


def test_eval_benchmark_non_oracle_s1(tmp_path: Path) -> None:
    from plugins.ttc_router import eval_benchmark

    ds = tmp_path / "bench.jsonl"
    ds.write_text('{"prompt": "1+1?", "gold": "2", "task": "math"}\n', encoding="utf-8")
    verify_calls = [0]

    def _spy_verify(pred: str, gold: str) -> bool:
        verify_calls[0] += 1
        return "2" in pred

    with patch("plugins.ttc_router.generate_with_free_cascade", return_value=(r"\boxed{2}", "mock")), patch(
        "plugins.ttc_router.verify_math", side_effect=_spy_verify
    ):
        res = eval_benchmark(ds, mode="s1", k_samples=3)
    assert res["passed"] == 1
    assert verify_calls[0] == 1


def test_feistel_next_batch_wrap_around() -> None:
    c = FeistelDataCursor(10, seed=42, start_idx=8)
    batch = c.next_batch_indices(4)
    assert len(batch) == 4
    assert all(0 <= x < 10 for x in batch)
    assert c.idx == 2


def test_dispatch_cancel_requested_and_kaggle_bundle(tmp_path) -> None:
    import dispatch as disp
    for out in ("status: CANCEL_REQUESTED", "CANCELREQUESTED"):
        mock_res = subprocess.CompletedProcess(["kaggle"], 0, out, "")
        with patch("dispatch.subprocess.run", return_value=mock_res):
            assert not disp.kaggle_kernel_is_idle("owner/test-kernel")
    entry = tmp_path / "run.py"
    entry.write_text("print('ok')\n", encoding="utf-8")
    dep = tmp_path / "dep.py"
    dep.write_text("X = 1\n", encoding="utf-8")
    bundle_name = disp._build_kaggle_bundle(tmp_path, entry, [(dep, "dep.py")])
    bundled_src = (tmp_path / bundle_name).read_text(encoding="utf-8")
    compile(bundled_src, bundle_name, "exec")
    assert "base64.b64decode" in bundled_src


def test_auto_research_budget_pool_and_mup() -> None:
    from engines.auto_research import choose_optimal_backend, mup_transfer_config
    quotas = [
        {"backend": "modal_l4", "active_sessions": 0, "max_concurrent": 2, "budget_pool": "mp", "used_cents": 80, "monthly_limit_cents": 100},
        {"backend": "modal_a100", "active_sessions": 0, "max_concurrent": 2, "budget_pool": "mp", "used_cents": 20, "monthly_limit_cents": 100},
        {"backend": "kaggle_t4", "active_sessions": 0, "max_concurrent": 1, "used_sec": 0, "weekly_limit_sec": 36000},
    ]
    assert choose_optimal_backend("train", "qwen-7b", quotas, cloud_only=True) == "kaggle_t4"
    quotas_disabled = [
        {"backend": "gh_actions", "active_sessions": 0, "max_concurrent": 1, "used_sec": 120000, "monthly_limit_sec": 120000},
        {"backend": "local_4060", "active_sessions": 0, "max_concurrent": 0},
        {"backend": "kaggle_t4", "active_sessions": 0, "max_concurrent": 1},
    ]
    assert choose_optimal_backend("eval", "qwen-1.5b", quotas_disabled, cloud_only=True) == "gh_actions"
    assert choose_optimal_backend("proxy_search", "qwen-1.5b", quotas_disabled, cloud_only=False) == "kaggle_t4"
    try:
        mup_transfer_config({"lr": 1e-4}, 0, 1024, "m")
        assert False
    except ValueError:
        pass
