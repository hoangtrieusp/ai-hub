# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Model compression engine: distillation, structured/unstructured pruning, and quantization."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = ("distill", "prune", "quantize")
SUPPORTED_PRUNE_METHODS: tuple[str, ...] = ("l1_unstructured", "ln_structured")


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for compress_worker")
    if not spec.model_id:
        raise ValueError("model_id is required for compress_worker")
    hp = spec.hyperparams or {}
    if spec.task_type == "prune":
        if "sparsity" in hp:
            sparsity = float(hp["sparsity"])
            if not (0.0 < sparsity < 1.0):
                raise ValueError("hyperparams.sparsity must be strictly between 0 and 1")
        prune_method = str(hp.get("prune_method", "l1_unstructured")).strip().lower()
        if prune_method not in SUPPORTED_PRUNE_METHODS:
            raise ValueError(
                f"Unsupported hyperparams.prune_method {prune_method!r} "
                f"(expected one of {SUPPORTED_PRUNE_METHODS})"
            )
    elif spec.task_type == "quantize":
        bits = int(hp.get("bits", 4))
        if bits not in (4, 8):
            raise ValueError("hyperparams.bits must be 4 or 8 for quantize")
    elif spec.task_type == "distill":
        if "temperature" in hp and float(hp["temperature"]) <= 0.0:
            raise ValueError("hyperparams.temperature must be > 0")
        if "alpha" in hp and not (0.0 <= float(hp["alpha"]) <= 1.0):
            raise ValueError("hyperparams.alpha must be in [0.0, 1.0]")


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _extract_distill_texts(dataset_path: str) -> list[str]:
    path = Path(dataset_path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    def _row_to_text(row: Any) -> str:
        if isinstance(row, str):
            return row.strip()
        if not isinstance(row, dict):
            return str(row).strip()
        if row.get("text"):
            return str(row["text"]).strip()
        if "prompt" in row or "completion" in row:
            return f"{row.get('prompt', '')}\n{row.get('completion', '')}".strip()
        if "instruction" in row or "output" in row:
            inp = f"\n{row['input']}" if row.get("input") else ""
            return f"{row.get('instruction', '')}{inp}\n{row.get('output', '')}".strip()
        if isinstance(row.get("messages"), list):
            parts = [str(m.get("content", "")) for m in row["messages"] if isinstance(m, dict)]
            return "\n".join(p for p in parts if p).strip()
        return json.dumps(row, ensure_ascii=False)

    if path.suffix.lower() == ".txt":
        return [line.strip() for line in raw.splitlines() if line.strip()]
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset must be a list")
        return [text for item in parsed if (text := _row_to_text(item))]
    texts: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            texts.append(line)
        else:
            text = _row_to_text(obj)
            if text:
                texts.append(text)
    return texts


def _compute_sparsity(model: Any, torch_mod: Any) -> dict[str, Any]:
    linear_zeros = 0
    linear_total = 0
    for module in model.modules():
        if isinstance(module, torch_mod.nn.Linear):
            w = module.weight.detach()
            linear_zeros += int((w == 0).sum().item())
            linear_total += int(w.numel())

    total_zeros = 0
    total_params = 0
    for param in model.parameters():
        p = param.detach()
        total_zeros += int((p == 0).sum().item())
        total_params += int(p.numel())

    return {
        "linear_zero_params": linear_zeros,
        "linear_total_params": linear_total,
        "linear_sparsity": round(linear_zeros / linear_total, 6) if linear_total else 0.0,
        "total_zero_params": total_zeros,
        "total_params": total_params,
        "global_sparsity": round(total_zeros / total_params, 6) if total_params else 0.0,
    }


def _resolve_compute_dtype(torch_mod: Any, raw_dtype: Any) -> Any:
    name = str(raw_dtype or "bfloat16").strip().lower()
    mapping = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }
    return mapping.get(name, torch_mod.bfloat16)


def _run_quantize(
    cfg: EngineSpec,
    hp: dict[str, Any],
    final_dir: Path,
    torch_mod: Any,
    transformers_mod: Any,
) -> tuple[dict[str, Any], int, float, str]:
    bits = int(hp.get("bits", 4))
    if bits not in (4, 8):
        raise ValueError("hyperparams.bits must be 4 or 8 for quantize")

    t0 = time.perf_counter()
    if bits == 4:
        quant_type = str(hp.get("bnb_4bit_quant_type", "nf4"))
        use_double_quant = bool(hp.get("bnb_4bit_use_double_quant", True))
        compute_dtype_name = str(hp.get("bnb_4bit_compute_dtype", "bfloat16"))
        quant_cfg = transformers_mod.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=use_double_quant,
            bnb_4bit_compute_dtype=_resolve_compute_dtype(torch_mod, compute_dtype_name),
        )
    else:
        quant_type = "int8"
        use_double_quant = False
        compute_dtype_name = "float16"
        quant_cfg = transformers_mod.BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=float(hp.get("llm_int8_threshold", 6.0)),
        )

    model = transformers_mod.AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=quant_cfg,
        device_map=hp.get("device_map", "auto"),
        trust_remote_code=False,
    )
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    elapsed_sec = max(1e-6, time.perf_counter() - t0)

    total_params = sum(int(p.numel()) for p in model.parameters())
    output_bytes = _dir_size_bytes(final_dir)
    output_mb = round(output_bytes / (1024 * 1024), 4)
    memory_mb = None
    if hasattr(model, "get_memory_footprint"):
        try:
            memory_mb = round(float(model.get_memory_footprint()) / (1024 * 1024), 4)
        except Exception:
            memory_mb = None

    if total_params > 0:
        throughput = round((total_params / 1e6) / elapsed_sec, 4)
        throughput_unit = "M_params/sec"
    else:
        throughput = round(output_mb / elapsed_sec, 4)
        throughput_unit = "MB/sec"

    metrics: dict[str, Any] = {
        "task_type": "quantize",
        "bits": bits,
        "quant_type": quant_type,
        "double_quant": use_double_quant,
        "compute_dtype": compute_dtype_name,
        "total_params": total_params,
        "output_size_bytes": output_bytes,
        "output_size_mb": output_mb,
        "memory_footprint_mb": memory_mb,
        "elapsed_sec": round(elapsed_sec, 4),
    }
    return metrics, 1, throughput, throughput_unit


def _run_prune(
    cfg: EngineSpec,
    hp: dict[str, Any],
    final_dir: Path,
    cb: TrainCallbacks,
    torch_mod: Any,
    transformers_mod: Any,
) -> tuple[dict[str, Any], int, float, str, bool]:
    sparsity = float(hp.get("sparsity", 0.3))
    if not (0.0 < sparsity < 1.0):
        raise ValueError("hyperparams.sparsity must be strictly between 0 and 1")
    prune_method = str(hp.get("prune_method", "l1_unstructured")).strip().lower()
    if prune_method not in SUPPORTED_PRUNE_METHODS:
        raise ValueError(
            f"Unsupported hyperparams.prune_method {prune_method!r} "
            f"(expected one of {SUPPORTED_PRUNE_METHODS})"
        )
    prune_n = float(hp.get("prune_n", 2))
    prune_dim = int(hp.get("prune_dim", 0))

    import torch.nn.utils.prune as prune_utils

    t0 = time.perf_counter()
    model = transformers_mod.AutoModelForCausalLM.from_pretrained(cfg.model_id, trust_remote_code=False)
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)

    before_stats = _compute_sparsity(model, torch_mod)
    linear_modules = [m for m in model.modules() if isinstance(m, torch_mod.nn.Linear)]
    pruned_layers = 0
    stopped_early = False

    for idx, module in enumerate(linear_modules, start=1):
        if cb.should_stop():
            stopped_early = True
            break
        if prune_method == "ln_structured":
            prune_utils.ln_structured(module, name="weight", amount=sparsity, n=prune_n, dim=prune_dim)
        else:
            prune_utils.l1_unstructured(module, name="weight", amount=sparsity)
        prune_utils.remove(module, "weight")
        pruned_layers += 1
        cb.report_step(step=idx, total_steps=len(linear_modules))

    after_stats = _compute_sparsity(model, torch_mod)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    elapsed_sec = max(1e-6, time.perf_counter() - t0)

    output_bytes = _dir_size_bytes(final_dir)
    throughput = round(pruned_layers / elapsed_sec, 4)
    metrics: dict[str, Any] = {
        "task_type": "prune",
        "prune_method": prune_method,
        "target_sparsity": sparsity,
        "pruned_layers": pruned_layers,
        "total_linear_layers": len(linear_modules),
        "sparsity_before": before_stats["linear_sparsity"],
        "sparsity_after": after_stats["linear_sparsity"],
        "global_sparsity_before": before_stats["global_sparsity"],
        "global_sparsity_after": after_stats["global_sparsity"],
        "linear_zero_params_after": after_stats["linear_zero_params"],
        "linear_total_params": after_stats["linear_total_params"],
        "output_size_bytes": output_bytes,
        "output_size_mb": round(output_bytes / (1024 * 1024), 4),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    return metrics, pruned_layers, throughput, "layers/sec", stopped_early


def _run_distill(
    cfg: EngineSpec,
    hp: dict[str, Any],
    final_dir: Path,
    cb: TrainCallbacks,
    torch_mod: Any,
    transformers_mod: Any,
) -> tuple[dict[str, Any], int, float, str, bool]:
    teacher_id = str(hp.get("teacher_model_id") or "").strip()
    if not teacher_id:
        raise ValueError("hyperparams.teacher_model_id is required for distill")
    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for distill")

    temperature = float(hp.get("temperature", 2.0))
    alpha = float(hp.get("alpha", 0.5))
    max_steps = max(1, int(hp.get("max_steps", 100)))
    lr = float(hp.get("learning_rate", 5e-5))
    batch_size = max(1, int(hp.get("batch_size", 2)))
    max_seq_len = max(8, int(hp.get("max_seq_length", 512)))
    max_grad_norm = float(hp.get("max_grad_norm", 1.0))
    weight_decay = float(hp.get("weight_decay", 0.01))

    if temperature <= 0.0:
        raise ValueError("hyperparams.temperature must be > 0")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("hyperparams.alpha must be in [0.0, 1.0]")

    texts = _extract_distill_texts(cfg.dataset_path)
    if not texts:
        raise ValueError("Distillation dataset is empty")

    torch_mod.manual_seed(cfg.seed)
    device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=False)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    student = transformers_mod.AutoModelForCausalLM.from_pretrained(cfg.model_id, trust_remote_code=False).to(device)
    teacher = transformers_mod.AutoModelForCausalLM.from_pretrained(teacher_id, trust_remote_code=False).to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    student.train()

    optimizer = torch_mod.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    functional = torch_mod.nn.functional

    t0 = time.perf_counter()
    completed_steps = 0
    samples_processed = 0
    stopped_early = False
    last_loss = 0.0
    last_kl_loss = 0.0
    last_ce_loss = 0.0
    loss_sum = 0.0

    for step in range(1, max_steps + 1):
        if cb.should_stop():
            stopped_early = True
            break

        batch_start = ((step - 1) * batch_size) % len(texts)
        batch_texts = [texts[(batch_start + offset) % len(texts)] for offset in range(batch_size)]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        labels = input_ids.clone()
        if tokenizer.pad_token_id is not None:
            labels[attention_mask == 0] = -100

        student_out = student(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        with torch_mod.no_grad():
            teacher_out = teacher(input_ids=input_ids, attention_mask=attention_mask)

        s_logits = student_out.logits
        t_logits = teacher_out.logits
        min_vocab = min(s_logits.size(-1), t_logits.size(-1))

        if s_logits.size(1) > 1:
            shift_s = s_logits[:, :-1, :min_vocab]
            shift_t = t_logits[:, :-1, :min_vocab]
            shift_mask = attention_mask[:, 1:].float()
        else:
            shift_s = s_logits[:, :, :min_vocab]
            shift_t = t_logits[:, :, :min_vocab]
            shift_mask = attention_mask.float()

        student_log_probs = functional.log_softmax(shift_s / temperature, dim=-1)
        teacher_probs = functional.softmax(shift_t / temperature, dim=-1)
        kl_per_token = functional.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
        kl_loss = ((kl_per_token * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)) * (temperature ** 2)

        ce_loss = student_out.loss if student_out.loss is not None else kl_loss.new_tensor(0.0)
        loss = alpha * kl_loss + (1.0 - alpha) * ce_loss

        optimizer.zero_grad()
        loss.backward()
        if max_grad_norm > 0.0:
            torch_mod.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
        optimizer.step()

        last_loss = float(loss.item())
        last_kl_loss = float(kl_loss.item())
        last_ce_loss = float(ce_loss.item())
        loss_sum += last_loss
        completed_steps = step
        samples_processed += len(batch_texts)

        cb.report_step(
            step=step,
            total_steps=max_steps,
            loss=last_loss,
            metrics={"kl_loss": round(last_kl_loss, 6), "ce_loss": round(last_ce_loss, 6)},
        )
        if cb.should_stop():
            stopped_early = True
            break

    elapsed_sec = max(1e-6, time.perf_counter() - t0)
    student.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    samples_per_sec = samples_processed / elapsed_sec
    steps_per_sec = completed_steps / elapsed_sec
    avg_loss = loss_sum / completed_steps if completed_steps > 0 else 0.0
    metrics: dict[str, Any] = {
        "task_type": "distill",
        "student_model_id": cfg.model_id,
        "teacher_model_id": teacher_id,
        "temperature": temperature,
        "alpha": alpha,
        "learning_rate": lr,
        "max_steps": max_steps,
        "final_step": completed_steps,
        "final_loss": round(last_loss, 6),
        "avg_loss": round(avg_loss, 6),
        "final_kl_loss": round(last_kl_loss, 6),
        "final_ce_loss": round(last_ce_loss, 6),
        "samples_processed": samples_processed,
        "elapsed_sec": round(elapsed_sec, 4),
        "samples_per_sec": round(samples_per_sec, 4),
        "steps_per_sec": round(steps_per_sec, 4),
        "output_size_mb": round(_dir_size_bytes(final_dir) / (1024 * 1024), 4),
    }
    return metrics, completed_steps, round(samples_per_sec, 4), "samples/sec", stopped_early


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

    extra = "quant" if cfg.task_type == "quantize" else "compress"
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise missing_dep_error(exc.name or "torch/transformers", extra) from None

    hp = dict(cfg.hyperparams or {})
    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    stopped_early = False
    if cfg.task_type == "quantize":
        metrics, final_step, throughput, throughput_unit = _run_quantize(
            cfg, hp, final_dir, torch, transformers
        )
    elif cfg.task_type == "prune":
        metrics, final_step, throughput, throughput_unit, stopped_early = _run_prune(
            cfg, hp, final_dir, cb, torch, transformers
        )
    else:
        metrics, final_step, throughput, throughput_unit, stopped_early = _run_distill(
            cfg, hp, final_dir, cb, torch, transformers
        )

    cb.save_checkpoint(final_dir, final_step, metrics)
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.log_metrics(metrics)

    status = "preempted" if stopped_early else "completed"
    return TrainResult(
        status=status,
        final_step=final_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=throughput,
        throughput_unit=throughput_unit,
    )
