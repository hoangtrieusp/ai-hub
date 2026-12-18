# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Wave 7 regression tests and universal multi-model registry tests."""

from __future__ import annotations

import importlib
import json
import sqlite3
import tomllib
from pathlib import Path

import pytest


def test_registry_covers_all_model_families() -> None:
    from engines.registry import REGISTRY, list_engines, resolve_engine

    families = {entry.family for entry in REGISTRY.values()}
    expected_families = {
        "llm",
        "llm_rl",
        "embed",
        "compress",
        "vision",
        "vlm",
        "audio",
        "diffusion",
        "tabular",
        "timeseries",
        "graph_rl",
    }
    assert expected_families.issubset(families)
    assert len(list_engines()) >= 40
    assert len(list_engines(family="tabular")) == 5

    # Backward compatibility aliases
    assert resolve_engine(None).task_type == "sft_lora"
    assert resolve_engine("").task_type == "sft_lora"
    assert resolve_engine("qlora").task_type == "sft_lora"
    assert resolve_engine("llm").task_type == "sft_lora"
    assert resolve_engine("vision").task_type == "vision"

    # Explicit task_type overrides engine alias
    assert resolve_engine("llm", "pref_dpo").task_type == "pref_dpo"
    assert resolve_engine("llm", "rl_grpo").task_type == "rl_grpo"
    assert resolve_engine("tabular", "lightgbm").task_type == "lightgbm"

    with pytest.raises(ValueError):
        resolve_engine("nonexistent_engine")
    with pytest.raises(ValueError):
        resolve_engine("llm", "nonexistent_task")


def test_new_engine_modules_import_lazily_without_heavy_deps() -> None:
    modules = [
        "engines.base",
        "engines.registry",
        "engines.multimodal_worker",
        "engines.train_trl_pref",
        "engines.train_grpo",
        "engines.train_embed",
        "engines.compress_worker",
        "engines.vision_ext",
        "engines.vlm",
        "engines.audio",
        "engines.diffusion",
        "engines.tabular",
        "engines.timeseries",
        "engines.graph_rl",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_base_engine_spec_and_atomic_write(tmp_path: Path) -> None:
    from engines.base import EngineSpec, TrainCallbacks, atomic_write_json, validate_config_keys

    spec = EngineSpec.from_dict(
        {"engine": "llm", "task_type": "pref_dpo", "model_id": "test/model", "custom_flag": True}
    )
    assert spec.task_type == "pref_dpo"
    assert spec.extra["custom_flag"] is True

    out = atomic_write_json(tmp_path / "metrics.json", {"loss": 0.42, "step": 10})
    assert json.loads(out.read_text(encoding="utf-8")) == {"loss": 0.42, "step": 10}

    validate_config_keys({"model_id": "x"}, required=("model_id",), allowed=("model_id", "lr"))
    with pytest.raises(ValueError):
        validate_config_keys({}, required=("model_id",))
    with pytest.raises(ValueError):
        validate_config_keys({"bad": 1}, allowed=("model_id",))

    cb = TrainCallbacks()
    assert cb.should_stop() is False
    assert cb.remaining_wall_sec() > 0


def test_wave7_dispatch_relpath_and_loopback() -> None:
    import dispatch

    with pytest.raises(ValueError):
        dispatch._normalize_posix_relpath("C:foo/bar")
    with pytest.raises(ValueError):
        dispatch._normalize_posix_relpath("good\x00bad")
    with pytest.raises(ValueError):
        dispatch._normalize_posix_relpath("../escape")
    assert dispatch._normalize_posix_relpath("data/train.jsonl") == "data/train.jsonl"

    src = Path("dispatch.py").read_text(encoding="utf-8")
    assert '"::1"' in src


def test_wave7_data_factory_forbidden_names() -> None:
    from engines.data_factory import _is_safe_python_source

    assert not _is_safe_python_source("exit(0)")
    assert not _is_safe_python_source("quit(0)")
    assert not _is_safe_python_source("help()")


def test_wave7_worker_wrapper_and_cloudflare_invariants() -> None:
    wrapper = Path("worker_wrapper.py").read_text(encoding="utf-8")
    assert 'state["preempt_reason"] or sig_reason[0]' in wrapper
    assert 'remote_act == "monthly_budget_cap"' in wrapper
    assert '"::1"' in wrapper

    schema = Path("cloudflare/schema.sql").read_text(encoding="utf-8")
    assert "engine TEXT DEFAULT 'qlora'" in schema
    assert "modality TEXT DEFAULT 'text'" in schema
    assert "task_type TEXT DEFAULT 'sft_lora'" in schema
    assert "throughput REAL" in schema

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema)
    finally:
        conn.close()

    worker_ts = Path("cloudflare/worker.ts").read_text(encoding="utf-8")
    assert "const ENGINE_RULES:" in worker_ts
    assert "SELECT DISTINCT budget_pool FROM backend_quotas" in worker_ts
    assert "WHERE backend = ? AND changes() > 0" in worker_ts


def test_wave7_vision_and_modal_fixes() -> None:
    vw = Path("engines/vision_worker.py").read_text(encoding="utf-8")
    assert "CLOUDFLARE_API_TOKEN" in vw
    assert "AI_HUB_RESUME_DIR" in vw

    mv = Path("modal_vision.py").read_text(encoding="utf-8")
    assert "torch==2.5.1" in mv
    assert "torchvision==0.20.1" in mv
    assert "albumentations" in mv
    assert "diffusers" in mv


@pytest.mark.parametrize(
    ("module_name", "valid_task", "requires_model_id"),
    [
        ("engines.train_trl_pref", "pref_dpo", True),
        ("engines.train_grpo", "rl_grpo", True),
        ("engines.train_embed", "embedding", True),
        ("engines.compress_worker", "quantize", True),
        ("engines.vision_ext", "vision_cls", False),
        ("engines.vlm", "vlm_sft", True),
        ("engines.audio", "whisper_asr_lora", True),
        ("engines.diffusion", "sdxl_lora", True),
        ("engines.tabular", "xgboost", False),
        ("engines.timeseries", "patchtst", False),
        ("engines.graph_rl", "sb3_ppo", False),
    ],
)
def test_all_11_new_engines_validate_config_error_paths(
    module_name: str,
    valid_task: str,
    requires_model_id: bool,
) -> None:
    from engines.base import EngineSpec

    mod = importlib.import_module(module_name)
    validate_fn = mod.validate_config

    # Unsupported task_type must raise ValueError
    bad_task_spec = EngineSpec(engine=module_name, task_type="invalid_task_xyz", model_id="org/model")
    with pytest.raises(ValueError, match="Unsupported task_type"):
        validate_fn(bad_task_spec)

    # Missing model_id must raise ValueError for modules that require it
    no_model_spec = EngineSpec(engine=module_name, task_type=valid_task, model_id="")
    if requires_model_id:
        with pytest.raises(ValueError, match="model_id is required"):
            validate_fn(no_model_spec)
    else:
        validate_fn(no_model_spec)

    # Valid spec must succeed
    valid_spec = EngineSpec(engine=module_name, task_type=valid_task, model_id="org/model")
    validate_fn(valid_spec)


def test_multimodal_worker_run_spec_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from engines import multimodal_worker
    from engines.base import EngineSpec, TrainCallbacks, TrainResult
    from engines.registry import EngineEntry

    fake_entry = EngineEntry(
        task_type="fake_task",
        family="tabular",
        modality="tabular",
        module="engines.tabular",
        entrypoint="train",
        execution_mode="python",
        allowed_stages=("train", "eval"),
        allowed_backends=("local_4060",),
        default_ckpt_type="full_state",
        extra_group="tabular",
        min_vram_gb=0.0,
    )

    def _fake_train(spec: EngineSpec, work_dir: Path, callbacks: TrainCallbacks) -> TrainResult:
        callbacks.report_step(step=5, total_steps=10, loss=0.25, metrics={"val_acc": 0.91})
        ckpt_dir = work_dir / "ckpt_step_5"
        callbacks.save_checkpoint(ckpt_dir, step=5, metadata={"tag": "unit"})
        return TrainResult(
            status="completed",
            final_step=10,
            metrics={"eval_score": 0.95},
            checkpoint_dir=str(ckpt_dir),
            artifact_paths=[str(ckpt_dir / "checkpoint_meta.json")],
            throughput=128.5,
            throughput_unit="samples/s",
        )

    monkeypatch.setattr(multimodal_worker, "resolve_engine", lambda _e, _t: fake_entry)
    monkeypatch.setattr(multimodal_worker, "load_engine_callable", lambda _entry: _fake_train)

    out_dir = tmp_path / "run_out"
    spec = EngineSpec(engine="tabular", task_type="fake_task", model_id="dummy", output_dir=str(out_dir))
    result = multimodal_worker.run_spec(spec, work_dir=out_dir)

    assert isinstance(result, TrainResult)
    serialized = result.to_dict()
    assert serialized["status"] == "completed"
    assert serialized["final_step"] == 10
    assert serialized["metrics"] == {"eval_score": 0.95}
    assert serialized["throughput"] == pytest.approx(128.5)
    assert serialized["throughput_unit"] == "samples/s"
    assert serialized["error"] is None
    assert json.loads(json.dumps(serialized)) == serialized

    metrics_file = out_dir / "metrics.json"
    assert metrics_file.is_file()
    persisted = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert persisted["status"] == "completed"
    assert persisted["step"] == 5
    assert persisted["loss"] == pytest.approx(0.25)
    assert persisted["val_acc"] == pytest.approx(0.91)
    assert persisted["eval_score"] == pytest.approx(0.95)

    ckpt_meta = out_dir / "ckpt_step_5" / "checkpoint_meta.json"
    assert ckpt_meta.is_file()
    assert json.loads(ckpt_meta.read_text(encoding="utf-8")) == {"step": 5, "tag": "unit"}


def test_missing_dep_error_format() -> None:
    from engines.base import missing_dep_error

    err = missing_dep_error("trl", "llm-trl")
    assert isinstance(err, RuntimeError)
    msg = str(err)
    assert "Missing optional dependency 'trl'" in msg
    assert "pip install -e '.[llm-trl]'" in msg


def test_check_backend_and_stage_allowed_representative_families() -> None:
    from engines.registry import check_backend_allowed, check_stage_allowed, resolve_engine

    # vision (legacy subprocess vision_worker): restricted to _VISION_BACKENDS
    vision_entry = resolve_engine("vision")
    assert check_backend_allowed(vision_entry, "modal_l4") is True
    assert check_backend_allowed(vision_entry, "MODAL_A100") is True
    assert check_backend_allowed(vision_entry, "local_4060") is False
    assert check_backend_allowed(vision_entry, "kaggle_t4") is False
    assert check_backend_allowed(vision_entry, "gh_actions") is False
    assert check_stage_allowed(vision_entry, "train") is True
    assert check_stage_allowed(vision_entry, "eval") is True
    assert check_stage_allowed(vision_entry, "proxy_search") is True
    assert check_stage_allowed(vision_entry, "data_prep") is False

    # tabular: allowed on all backends including CPU/gh_actions
    tabular_entry = resolve_engine("tabular")
    assert check_backend_allowed(tabular_entry, "local_4060") is True
    assert check_backend_allowed(tabular_entry, "gh_actions") is True
    assert check_backend_allowed(tabular_entry, "kaggle_tpu") is True
    assert check_backend_allowed(tabular_entry, "unknown_backend") is False
    assert check_stage_allowed(tabular_entry, "train") is True
    assert check_stage_allowed(tabular_entry, "eval") is True
    assert check_stage_allowed(tabular_entry, "data_prep") is False

    # flux_lora: high-VRAM diffusion restricted to modal_l4 / modal_a100 / molab_96g
    flux_entry = resolve_engine("diffusion", "flux_lora")
    assert check_backend_allowed(flux_entry, "modal_l4") is True
    assert check_backend_allowed(flux_entry, "modal_a100") is True
    assert check_backend_allowed(flux_entry, "molab_96g") is True
    assert check_backend_allowed(flux_entry, "local_4060") is False
    assert check_backend_allowed(flux_entry, "kaggle_t4") is False
    assert check_stage_allowed(flux_entry, "train") is True
    assert check_stage_allowed(flux_entry, "eval") is True

    # chronos_eval: eval-only stage, allowed on GPU + gh_actions
    chronos_entry = resolve_engine("timeseries", "chronos_eval")
    assert check_backend_allowed(chronos_entry, "local_4060") is True
    assert check_backend_allowed(chronos_entry, "gh_actions") is True
    assert check_backend_allowed(chronos_entry, "kaggle_tpu") is False
    assert check_stage_allowed(chronos_entry, "eval") is True
    assert check_stage_allowed(chronos_entry, "train") is False
    assert check_stage_allowed(chronos_entry, "proxy_search") is False


def test_pyproject_toml_parses_and_contains_expected_optional_deps() -> None:
    from engines.registry import REGISTRY

    pyproject_path = Path("pyproject.toml")
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert data["project"]["name"] == "ai-hub"
    opt_deps = data["project"]["optional-dependencies"]
    expected_groups = {
        "llm",
        "llm-trl",
        "rl",
        "embed",
        "compress",
        "quant",
        "vision",
        "vlm",
        "audio",
        "diffusion",
        "tabular",
        "timeseries",
        "graph",
        "dev",
    }
    assert expected_groups.issubset(opt_deps.keys())
    for group in expected_groups:
        assert isinstance(opt_deps[group], list) and len(opt_deps[group]) > 0

    # Every extra_group declared in engines.registry must exist in pyproject.toml
    registry_extras = {entry.extra_group for entry in REGISTRY.values()}
    assert registry_extras.issubset(opt_deps.keys())
