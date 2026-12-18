# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Vision-Language Model (VLM) fine-tuning engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "qwen25_vl_lora",
    "llava_lora",
    "gemma3_vl_lora",
    "vlm_sft",
)

_DEFAULT_LORA_TARGETS: dict[str, list[str]] = {
    "qwen25_vl_lora": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "llava_lora": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "gemma3_vl_lora": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "vlm_sft": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for vlm engine")
    if not spec.model_id:
        raise ValueError("model_id is required for vlm engine")


def _load_vlm_records(dataset_path: str) -> tuple[list[dict[str, Any]], Path]:
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"VLM dataset file not found: {dataset_path}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"VLM dataset file is empty: {dataset_path}")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("JSON VLM dataset must be a list of records")
        return data, path.parent
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return records, path.parent


def _load_vlm_model(model_id: str, task_type: str, model_kwargs: dict[str, Any]) -> Any:
    import transformers

    if task_type == "qwen25_vl_lora" and hasattr(transformers, "Qwen2_5_VLForConditionalGeneration"):
        try:
            return transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        except Exception:
            pass

    if hasattr(transformers, "AutoModelForImageTextToText"):
        try:
            return transformers.AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
        except Exception:
            pass

    if hasattr(transformers, "Qwen2_5_VLForConditionalGeneration"):
        try:
            return transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        except Exception:
            pass

    if hasattr(transformers, "AutoModelForVision2Seq"):
        return transformers.AutoModelForVision2Seq.from_pretrained(model_id, **model_kwargs)

    raise RuntimeError(f"Could not resolve a VLM model class in transformers for {model_id!r}")


def _build_trainer_callback(cb: TrainCallbacks, max_steps: int, stop_flag: dict[str, bool]) -> Any:
    from transformers import TrainerCallback

    class _VlmCallbackBridge(TrainerCallback):
        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if cb.should_stop():
                stop_flag["preempted"] = True
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
            step = int(getattr(state, "global_step", 0))
            total = int(getattr(state, "max_steps", 0) or max_steps)
            log_dict = dict(logs or {})
            loss = log_dict.get("loss")
            cb.report_step(step, total, loss=float(loss) if loss is not None else None, metrics=log_dict)
            if cb.should_stop():
                stop_flag["preempted"] = True
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            step = int(getattr(state, "global_step", 0))
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{step}"
            cb.save_checkpoint(ckpt_dir if ckpt_dir.exists() else args.output_dir, step)
            return control

    return _VlmCallbackBridge()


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
        import peft
        import torch
        import transformers
        from PIL import Image
        from torch.utils.data import Dataset
    except ImportError as exc:
        raise missing_dep_error(exc.name or "transformers/peft/Pillow", "vlm") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for vlm engine (JSON/JSONL with image + messages/prompt/response)")

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    hp = dict(cfg.hyperparams or {})
    max_steps = int(hp.get("max_steps", 100))
    lr = float(hp.get("learning_rate", 2e-4 if cfg.task_type != "vlm_sft" else 2e-5))
    batch_size = int(hp.get("per_device_train_batch_size", hp.get("batch_size", 1)))
    grad_accum = int(hp.get("gradient_accumulation_steps", 4))
    max_seq_len = int(hp.get("max_seq_length", 1024))
    lora_r = int(hp.get("lora_r", 16))
    lora_alpha = int(hp.get("lora_alpha", 32))
    lora_dropout = float(hp.get("lora_dropout", 0.05))
    trust_remote_code = bool(hp.get("trust_remote_code", False))
    use_lora = bool(hp.get("use_lora", cfg.task_type != "vlm_sft"))

    records, base_dir = _load_vlm_records(cfg.dataset_path)
    processor = transformers.AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=trust_remote_code)

    has_cuda = torch.cuda.is_available()
    bf16_ok = has_cuda and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if has_cuda else torch.float32)

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if bool(hp.get("load_in_4bit", False)) and has_cuda:
        model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"

    model = _load_vlm_model(cfg.model_id, cfg.task_type, model_kwargs)
    if bool(hp.get("gradient_checkpointing", True)) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if use_lora:
        target_modules = hp.get("target_modules") or _DEFAULT_LORA_TARGETS[cfg.task_type]
        lora_cfg = peft.LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = peft.get_peft_model(model, lora_cfg)

    class _VlmDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return records[idx]

    def _resolve_image(rec: dict[str, Any]) -> Any:
        raw_img = rec.get("image") or rec.get("image_path")
        if raw_img is None and isinstance(rec.get("images"), list) and rec["images"]:
            raw_img = rec["images"][0]
        if raw_img is None:
            return Image.new("RGB", (224, 224), color=(0, 0, 0))
        img_p = Path(str(raw_img))
        if not img_p.is_absolute():
            img_p = base_dir / img_p
        return Image.open(img_p).convert("RGB")

    def _format_text(rec: dict[str, Any]) -> str:
        messages = rec.get("messages") or rec.get("conversations")
        if isinstance(messages, list) and hasattr(processor, "apply_chat_template"):
            try:
                return str(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
            except Exception:
                pass
        prompt = str(rec.get("prompt") or rec.get("question") or "Describe this image.")
        response = str(rec.get("response") or rec.get("answer") or rec.get("text") or "")
        return f"User: {prompt}\nAssistant: {response}".strip()

    pad_token_id = getattr(getattr(processor, "tokenizer", None), "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(getattr(processor, "tokenizer", None), "eos_token_id", 0) or 0

    def _collate_fn(examples: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [_format_text(ex) for ex in examples]
        images = [_resolve_image(ex) for ex in examples]
        batch = processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[labels == pad_token_id] = -100
        batch["labels"] = labels
        return dict(batch)

    stop_flag = {"preempted": False}
    bridge_cb = _build_trainer_callback(cb, max_steps=max_steps, stop_flag=stop_flag)

    train_args = transformers.TrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_ratio=float(hp.get("warmup_ratio", 0.03)),
        lr_scheduler_type=str(hp.get("lr_scheduler_type", "cosine")),
        logging_steps=max(1, int(hp.get("logging_steps", 10))),
        save_steps=max(1, int(hp.get("save_steps", max(10, max_steps // 2)))),
        save_total_limit=int(hp.get("save_total_limit", 2)),
        bf16=bf16_ok,
        fp16=(has_cuda and not bf16_ok),
        remove_unused_columns=False,
        dataloader_pin_memory=has_cuda,
        report_to=[],
        seed=cfg.seed,
    )

    trainer = transformers.Trainer(
        model=model,
        args=train_args,
        train_dataset=_VlmDataset(),
        data_collator=_collate_fn,
        callbacks=[bridge_cb],
    )

    t0 = time.monotonic()
    train_output = trainer.train(resume_from_checkpoint=cfg.resume_dir or None)
    elapsed_sec = max(time.monotonic() - t0, 1e-6)

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    final_step = int(trainer.state.global_step)
    metrics: dict[str, Any] = {
        **dict(train_output.metrics or {}),
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "final_step": final_step,
        "max_steps": max_steps,
        "use_lora": use_lora,
        "lora_r": lora_r if use_lora else 0,
        "lora_alpha": lora_alpha if use_lora else 0,
        "train_samples": len(records),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, final_step, metrics)
    cb.log_metrics(metrics)

    return TrainResult(
        status="preempted" if stop_flag["preempted"] else "completed",
        final_step=final_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=round(final_step / elapsed_sec, 4),
        throughput_unit="steps/sec",
    )
