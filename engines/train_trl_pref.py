# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""TRL-based LLM post-training engine: DPO, ORPO, KTO, SimPO, full SFT, and CPT."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "pref_dpo",
    "pref_orpo",
    "pref_kto",
    "pref_simpo",
    "sft_full",
    "cpt",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def _parse_target_modules(raw: Any) -> str | list[str]:
    if raw is None:
        return "all-linear"
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned == "all-linear":
            return "all-linear"
        return [part.strip() for part in cleaned.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        items = [str(item).strip() for item in raw if str(item).strip()]
        return items or "all-linear"
    raise ValueError(f"Invalid target_modules value: {raw!r}")


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported task_type {spec.task_type!r} for train_trl_pref (expected one of {SUPPORTED_TASKS})"
        )
    if not spec.model_id:
        raise ValueError("model_id is required for train_trl_pref")
    hp = spec.hyperparams or {}
    if bool(hp.get("use_lora", False)):
        lora_r = int(hp.get("lora_r", 16))
        lora_dropout = float(hp.get("lora_dropout", 0.05))
        if lora_r <= 0:
            raise ValueError("hyperparams.lora_r must be > 0")
        if not (0.0 <= lora_dropout < 1.0):
            raise ValueError("hyperparams.lora_dropout must be in [0.0, 1.0)")
        _parse_target_modules(hp.get("target_modules"))


def _load_dataset(datasets_mod: Any, dataset_path: str, hp: dict[str, Any]) -> Any:
    split = str(hp.get("dataset_split", "train"))
    subset = hp.get("dataset_config_name") or hp.get("dataset_subset")
    path = Path(dataset_path)

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            builder = "parquet"
        elif suffix == ".csv":
            builder = "csv"
        else:
            builder = "json"
        return datasets_mod.load_dataset(builder, data_files=str(path), split=split)

    if path.is_dir():
        if (path / "dataset_info.json").exists() or (path / "dataset_dict.json").exists():
            loaded = datasets_mod.load_from_disk(str(path))
            return loaded[split] if hasattr(loaded, "keys") and split in loaded else loaded
        return datasets_mod.load_dataset(str(path), split=split)

    if subset:
        return datasets_mod.load_dataset(dataset_path, str(subset), split=split)
    return datasets_mod.load_dataset(dataset_path, split=split)


def _build_peft_config(hp: dict[str, Any]) -> Any:
    if not bool(hp.get("use_lora", False)):
        return None
    try:
        import peft
    except ImportError as exc:
        raise missing_dep_error(exc.name or "peft", "llm-trl") from None

    return peft.LoraConfig(
        r=int(hp.get("lora_r", 16)),
        lora_alpha=int(hp.get("lora_alpha", 32)),
        lora_dropout=float(hp.get("lora_dropout", 0.05)),
        target_modules=_parse_target_modules(hp.get("target_modules")),
        bias=str(hp.get("lora_bias", "none")),
        task_type="CAUSAL_LM",
    )


def _build_trainer_callback(transformers_mod: Any, cb: TrainCallbacks, total_steps: int) -> Any:
    class _EngineCallbackBridge(transformers_mod.TrainerCallback):
        def __init__(self) -> None:
            self.stopped_by_cb: bool = False
            self._last_reported_step: int = -1

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            step = int(getattr(state, "global_step", 0))
            max_steps = int(getattr(state, "max_steps", 0) or total_steps)
            metrics = dict(logs) if isinstance(logs, dict) else {}
            raw_loss = metrics.get("loss")
            loss = float(raw_loss) if isinstance(raw_loss, (int, float)) else None
            cb.report_step(step=step, total_steps=max_steps, loss=loss, metrics=metrics or None)
            self._last_reported_step = step
            if cb.should_stop():
                self.stopped_by_cb = True
                control.should_training_stop = True
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            step = int(getattr(state, "global_step", 0))
            max_steps = int(getattr(state, "max_steps", 0) or total_steps)
            if step != self._last_reported_step:
                cb.report_step(step=step, total_steps=max_steps)
                self._last_reported_step = step
            if cb.should_stop():
                self.stopped_by_cb = True
                control.should_training_stop = True
            return control

    return _EngineCallbackBridge()


def train(
    spec: EngineSpec | dict[str, Any],
    work_dir: Path | str,
    callbacks: TrainCallbacks | None = None,
) -> TrainResult:
    cfg = _normalize_spec(spec)
    validate_config(cfg)
    cb = callbacks or TrainCallbacks()
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch  # noqa: F401
        import transformers
        import datasets
        import trl
    except ImportError as exc:
        raise missing_dep_error(exc.name or "trl/transformers/datasets", "llm-trl") from None

    hp = dict(cfg.hyperparams or {})
    max_steps = int(hp.get("max_steps", 100))
    lr = float(hp.get("learning_rate", 2e-5 if cfg.task_type in ("sft_full", "cpt") else 5e-6))
    batch_size = int(hp.get("per_device_train_batch_size", 1))
    grad_accum = int(hp.get("gradient_accumulation_steps", 4))
    max_seq_len = int(hp.get("max_seq_length", 2048))
    logging_steps = max(1, int(hp.get("logging_steps", 10)))

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required to launch TRL training")

    peft_config = _build_peft_config(hp)
    bridge_cb = _build_trainer_callback(transformers, cb, max_steps)

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    ds = _load_dataset(datasets, cfg.dataset_path, hp)
    model = transformers.AutoModelForCausalLM.from_pretrained(cfg.model_id, trust_remote_code=False)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": ds,
        "processing_class": tokenizer,
        "callbacks": [bridge_cb],
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    if cfg.task_type == "pref_dpo":
        trainer_args = trl.DPOConfig(
            output_dir=str(out_dir),
            max_steps=max_steps,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            beta=float(hp.get("beta", 0.1)),
            max_length=max_seq_len,
            logging_steps=logging_steps,
            report_to=[],
            seed=cfg.seed,
        )
        trainer = trl.DPOTrainer(args=trainer_args, **trainer_kwargs)
    elif cfg.task_type == "pref_orpo":
        trainer_args = trl.ORPOConfig(
            output_dir=str(out_dir),
            max_steps=max_steps,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            beta=float(hp.get("beta", 0.1)),
            max_length=max_seq_len,
            logging_steps=logging_steps,
            report_to=[],
            seed=cfg.seed,
        )
        trainer = trl.ORPOTrainer(args=trainer_args, **trainer_kwargs)
    elif cfg.task_type == "pref_kto":
        trainer_args = trl.KTOConfig(
            output_dir=str(out_dir),
            max_steps=max_steps,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            beta=float(hp.get("beta", 0.1)),
            logging_steps=logging_steps,
            report_to=[],
            seed=cfg.seed,
        )
        trainer = trl.KTOTrainer(args=trainer_args, **trainer_kwargs)
    elif cfg.task_type == "pref_simpo":
        trainer_args = trl.CPOConfig(
            output_dir=str(out_dir),
            max_steps=max_steps,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            loss_type="simpo",
            cpo_alpha=0.0,
            beta=float(hp.get("beta", 2.0)),
            simpo_gamma=float(hp.get("simpo_gamma", 0.5)),
            max_length=max_seq_len,
            logging_steps=logging_steps,
            report_to=[],
            seed=cfg.seed,
        )
        trainer = trl.CPOTrainer(args=trainer_args, **trainer_kwargs)
    else:
        trainer_args = trl.SFTConfig(
            output_dir=str(out_dir),
            max_steps=max_steps,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            **({"max_length": max_seq_len} if "max_length" in getattr(trl.SFTConfig, "__dataclass_fields__", {}) else {"max_seq_length": max_seq_len}),
            packing=(cfg.task_type == "cpt"),
            logging_steps=logging_steps,
            report_to=[],
            seed=cfg.seed,
        )
        trainer = trl.SFTTrainer(args=trainer_args, **trainer_kwargs)

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    t0 = time.perf_counter()
    train_output = trainer.train(resume_from_checkpoint=cfg.resume_dir or None)
    elapsed_sec = max(1e-6, time.perf_counter() - t0)

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    final_step = int(trainer.state.global_step)
    cb.save_checkpoint(final_dir, final_step, {"task_type": cfg.task_type, "use_lora": peft_config is not None})

    metrics = dict(train_output.metrics or {})
    steps_per_sec = final_step / elapsed_sec
    reported_sps = metrics.get("train_samples_per_second")
    if isinstance(reported_sps, (int, float)) and reported_sps > 0:
        samples_per_sec = float(reported_sps)
    else:
        samples_per_sec = (final_step * batch_size * grad_accum) / elapsed_sec

    if samples_per_sec > 0:
        throughput = round(samples_per_sec, 4)
        throughput_unit = "samples/sec"
    else:
        throughput = round(steps_per_sec, 4)
        throughput_unit = "steps/sec"

    metrics["task_type"] = cfg.task_type
    metrics["use_lora"] = peft_config is not None
    metrics["final_step"] = final_step
    metrics["elapsed_sec"] = round(elapsed_sec, 4)
    metrics["steps_per_sec"] = round(steps_per_sec, 4)
    metrics["samples_per_sec"] = round(samples_per_sec, 4)
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.log_metrics(metrics)

    status = "preempted" if bridge_cb.stopped_by_cb else "completed"
    return TrainResult(
        status=status,
        final_step=final_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=throughput,
        throughput_unit=throughput_unit,
    )
