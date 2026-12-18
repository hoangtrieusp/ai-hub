# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""GRPO reinforcement learning engine for LLM reasoning post-training."""

from __future__ import annotations

import re

from engines.data_factory import extract_boxed
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = ("rl_grpo",)
SUPPORTED_REWARD_TYPES: tuple[str, ...] = ("exact", "math", "format", "combined")

_THINK_RE = re.compile(r"<think>(?P<body>.+?)</think>", flags=re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{(?P<body>[^{}]+)\}")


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
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for train_grpo")
    if not spec.model_id:
        raise ValueError("model_id is required for train_grpo")
    hp = spec.hyperparams or {}
    reward_type = str(hp.get("reward_type", "exact")).strip().lower()
    if reward_type not in SUPPORTED_REWARD_TYPES:
        raise ValueError(
            f"Unsupported hyperparams.reward_type {reward_type!r} "
            f"(expected one of {SUPPORTED_REWARD_TYPES})"
        )
    if bool(hp.get("use_lora", False)):
        lora_r = int(hp.get("lora_r", 16))
        lora_dropout = float(hp.get("lora_dropout", 0.05))
        if lora_r <= 0:
            raise ValueError("hyperparams.lora_r must be > 0")
        if not (0.0 <= lora_dropout < 1.0):
            raise ValueError("hyperparams.lora_dropout must be in [0.0, 1.0)")
        _parse_target_modules(hp.get("target_modules"))


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
        return str(first)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _extract_golds(completions: list[Any], kwargs: dict[str, Any]) -> list[str]:
    raw_golds = kwargs.get("answer") or kwargs.get("gold") or kwargs.get("solution")
    if raw_golds is None:
        return [""] * len(completions)
    if isinstance(raw_golds, str):
        return [raw_golds] * len(completions)
    golds = [str(g) for g in raw_golds]
    if len(golds) < len(completions):
        golds.extend([""] * (len(completions) - len(golds)))
    return golds[: len(completions)]


def _exact_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
    golds = _extract_golds(completions, kwargs)
    rewards: list[float] = []
    for comp, gold in zip(completions, golds):
        text = _extract_completion_text(comp).strip()
        target = gold.strip()
        if not target:
            rewards.append(0.0)
            continue
        boxed = _BOXED_RE.findall(text)
        candidate = boxed[-1].strip() if boxed else text
        matched = bool(candidate) and (candidate.lower() == target.lower())
        rewards.append(1.0 if matched else 0.0)
    return rewards


def _default_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
    return _exact_reward_fn(completions, **kwargs)


def _math_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
    from engines.data_factory import verify_math

    golds = _extract_golds(completions, kwargs)
    rewards: list[float] = []
    for comp, gold in zip(completions, golds):
        text = _extract_completion_text(comp)
        rewards.append(1.0 if verify_math(text, gold) else 0.0)
    return rewards


def _format_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
    rewards: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        score = 0.0
        think_match = _THINK_RE.search(text)
        if think_match and think_match.group("body").strip():
            score += 0.5
        boxed_match = extract_boxed(text) is not None
        if boxed_match and boxed_match.group("body").strip():
            score += 0.5
        rewards.append(score)
    return rewards


def build_reward_funcs(reward_type: str, hp: dict[str, Any] | None = None) -> list[Callable[..., list[float]]]:
    mode = str(reward_type or "exact").strip().lower()
    if mode not in SUPPORTED_REWARD_TYPES:
        raise ValueError(
            f"Unsupported reward_type {mode!r} (expected one of {SUPPORTED_REWARD_TYPES})"
        )
    if mode == "exact":
        return [_exact_reward_fn]
    if mode == "math":
        return [_math_reward_fn]
    if mode == "format":
        return [_format_reward_fn]

    cfg_hp = hp or {}
    format_weight = min(1.0, max(0.0, float(cfg_hp.get("format_weight", 0.2))))
    accuracy_weight = 1.0 - format_weight

    def _combined_reward_fn(completions: list[Any], **kwargs: Any) -> list[float]:
        math_scores = _math_reward_fn(completions, **kwargs)
        format_scores = _format_reward_fn(completions, **kwargs)
        return [
            round(accuracy_weight * m + format_weight * f, 6)
            for m, f in zip(math_scores, format_scores)
        ]

    return [_combined_reward_fn]


def _load_dataset(datasets_mod: Any, dataset_path: str, hp: dict[str, Any]) -> Any:
    split = str(hp.get("dataset_split", "train"))
    subset = hp.get("dataset_config_name") or hp.get("dataset_subset")
    path = Path(dataset_path)

    if path.is_file():
        suffix = path.suffix.lower()
        builder = "parquet" if suffix == ".parquet" else ("csv" if suffix == ".csv" else "json")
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
        raise missing_dep_error(exc.name or "peft", "rl") from None

    return peft.LoraConfig(
        r=int(hp.get("lora_r", 16)),
        lora_alpha=int(hp.get("lora_alpha", 32)),
        lora_dropout=float(hp.get("lora_dropout", 0.05)),
        target_modules=_parse_target_modules(hp.get("target_modules")),
        bias=str(hp.get("lora_bias", "none")),
        task_type="CAUSAL_LM",
    )


def _build_trainer_callback(transformers_mod: Any, cb: TrainCallbacks, total_steps: int) -> Any:
    class _GRPOEngineCallbackBridge(transformers_mod.TrainerCallback):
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

    return _GRPOEngineCallbackBridge()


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
        import datasets
        import transformers
        import trl
    except ImportError as exc:
        raise missing_dep_error(exc.name or "trl", "rl") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for rl_grpo")

    hp = dict(cfg.hyperparams or {})
    max_steps = int(hp.get("max_steps", 100))
    batch_size = int(hp.get("per_device_train_batch_size", 1))
    grad_accum = int(hp.get("gradient_accumulation_steps", 4))
    num_generations = int(hp.get("num_generations", 4))
    logging_steps = max(1, int(hp.get("logging_steps", 10)))
    reward_type = str(hp.get("reward_type", "exact")).strip().lower()

    reward_funcs = build_reward_funcs(reward_type, hp)
    peft_config = _build_peft_config(hp)
    bridge_cb = _build_trainer_callback(transformers, cb, max_steps)

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = _load_dataset(datasets, cfg.dataset_path, hp)
    grpo_args = trl.GRPOConfig(
        output_dir=str(out_dir),
        max_steps=max_steps,
        learning_rate=float(hp.get("learning_rate", 5e-6)),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_generations=num_generations,
        max_completion_length=int(hp.get("max_completion_length", 512)),
        logging_steps=logging_steps,
        report_to=[],
        seed=cfg.seed,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": cfg.model_id,
        "reward_funcs": reward_funcs,
        "args": grpo_args,
        "train_dataset": ds,
        "processing_class": tokenizer,
        "callbacks": [bridge_cb],
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer = trl.GRPOTrainer(**trainer_kwargs)

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    t0 = time.perf_counter()
    output = trainer.train(resume_from_checkpoint=cfg.resume_dir or None)
    elapsed_sec = max(1e-6, time.perf_counter() - t0)

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    final_step = int(trainer.state.global_step)
    cb.save_checkpoint(
        final_dir,
        final_step,
        {"task_type": cfg.task_type, "reward_type": reward_type, "use_lora": peft_config is not None},
    )

    metrics = dict(output.metrics or {})
    steps_per_sec = final_step / elapsed_sec
    reported_sps = metrics.get("train_samples_per_second")
    if isinstance(reported_sps, (int, float)) and reported_sps > 0:
        samples_per_sec = float(reported_sps)
    else:
        samples_per_sec = (final_step * batch_size * grad_accum * num_generations) / elapsed_sec

    if samples_per_sec > 0:
        throughput = round(samples_per_sec, 4)
        throughput_unit = "samples/sec"
    else:
        throughput = round(steps_per_sec, 4)
        throughput_unit = "steps/sec"

    metrics["task_type"] = cfg.task_type
    metrics["reward_type"] = reward_type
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
