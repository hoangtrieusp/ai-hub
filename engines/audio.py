# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Audio and speech training engine (Whisper ASR LoRA/FT, TTS cloning, audio classification)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "whisper_asr_lora",
    "whisper_asr_ft",
    "tts_clone",
    "audio_cls",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for audio engine")
    if not spec.model_id:
        raise ValueError("model_id is required for audio engine")


def _load_audio_manifest(dataset_path: str) -> tuple[list[dict[str, Any]], Path]:
    path = Path(dataset_path)
    if path.is_dir():
        # Folder-per-class layout for audio_cls or flat wav folder
        records: list[dict[str, Any]] = []
        for sub in sorted(path.iterdir()):
            if sub.is_dir():
                for af in sorted(sub.iterdir()):
                    if af.suffix.lower() in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
                        records.append({"audio_path": str(af), "label": sub.name})
        if records:
            return records, path
        raise FileNotFoundError(f"No audio files found in directory: {dataset_path}")

    if not path.is_file():
        raise FileNotFoundError(f"Audio manifest not found: {dataset_path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh)), path.parent
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON audio manifest must be a list of records")
        return data, path.parent
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines, path.parent


def _load_waveform(audio_path: Path, target_sr: int) -> Any:
    import torchaudio

    wav, sr = torchaudio.load(str(audio_path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return wav.squeeze(0)


def _build_trainer_callback(cb: TrainCallbacks, max_steps: int, stop_flag: dict[str, bool]) -> Any:
    from transformers import TrainerCallback

    class _AudioCallbackBridge(TrainerCallback):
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

    return _AudioCallbackBridge()


def _train_whisper_asr(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if not cfg.dataset_path:
        raise ValueError(f"dataset_path is required for {cfg.task_type}")

    hp = dict(cfg.hyperparams or {})
    sample_rate = int(hp.get("sample_rate", 16000))
    max_steps = int(hp.get("max_steps", 100))
    batch_size = int(hp.get("per_device_train_batch_size", hp.get("batch_size", 4)))
    grad_accum = int(hp.get("gradient_accumulation_steps", 2))
    lr = float(hp.get("learning_rate", 1e-4 if cfg.task_type == "whisper_asr_lora" else 1e-5))
    language = hp.get("language")
    task = str(hp.get("whisper_task", "transcribe"))

    records, base_dir = _load_audio_manifest(cfg.dataset_path)
    if not records:
        raise ValueError("Whisper ASR manifest is empty")

    processor = WhisperProcessor.from_pretrained(cfg.model_id, language=language, task=task)
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_id)
    if hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None
    if hasattr(model.config, "suppress_tokens"):
        model.config.suppress_tokens = []

    use_lora = cfg.task_type == "whisper_asr_lora"
    if use_lora:
        try:
            import peft
        except ImportError:
            raise missing_dep_error("peft", "audio") from None
        lora_cfg = peft.LoraConfig(
            r=int(hp.get("lora_r", 16)),
            lora_alpha=int(hp.get("lora_alpha", 32)),
            lora_dropout=float(hp.get("lora_dropout", 0.05)),
            target_modules=hp.get("target_modules") or ["q_proj", "v_proj"],
            bias="none",
        )
        model = peft.get_peft_model(model, lora_cfg)

    class _WhisperDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = records[idx]
            raw_path = Path(str(rec.get("audio_path") or rec["audio"]))
            if not raw_path.is_absolute():
                raw_path = base_dir / raw_path
            wav = _load_waveform(raw_path, sample_rate).numpy()
            feats = processor.feature_extractor(wav, sampling_rate=sample_rate).input_features[0]
            transcript = str(rec.get("text") or rec.get("transcript") or "")
            labels = processor.tokenizer(transcript).input_ids
            return {"input_features": feats, "labels": labels}

    def _collate_speech(features: list[dict[str, Any]]) -> dict[str, Any]:
        input_feats = [{"input_features": f["input_features"]} for f in features]
        batch = processor.feature_extractor.pad(input_feats, return_tensors="pt")
        label_feats = [{"input_ids": f["labels"]} for f in features]
        labels_batch = processor.tokenizer.pad(label_feats, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == model.config.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return dict(batch)

    stop_flag = {"preempted": False}
    bridge_cb = _build_trainer_callback(cb, max_steps=max_steps, stop_flag=stop_flag)
    has_cuda = torch.cuda.is_available()

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        warmup_steps=int(hp.get("warmup_steps", min(20, max_steps // 10))),
        logging_steps=max(1, int(hp.get("logging_steps", 10))),
        save_steps=max(1, int(hp.get("save_steps", max(10, max_steps // 2)))),
        save_total_limit=int(hp.get("save_total_limit", 2)),
        fp16=has_cuda and not torch.cuda.is_bf16_supported(),
        bf16=has_cuda and torch.cuda.is_bf16_supported(),
        remove_unused_columns=False,
        report_to=[],
        seed=cfg.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=_WhisperDataset(),
        data_collator=_collate_speech,
        processing_class=processor.feature_extractor,
        callbacks=[bridge_cb],
    )

    t0 = time.monotonic()
    train_output = trainer.train(resume_from_checkpoint=cfg.resume_dir or None)
    elapsed_sec = max(time.monotonic() - t0, 1e-6)

    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    final_step = int(trainer.state.global_step)
    metrics: dict[str, Any] = {
        **dict(train_output.metrics or {}),
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "sample_rate": sample_rate,
        "use_lora": use_lora,
        "train_samples": len(records),
        "final_step": final_step,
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


def _train_audio_cls(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoFeatureExtractor,
        AutoModelForAudioClassification,
        Trainer,
        TrainingArguments,
    )

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for audio_cls")

    hp = dict(cfg.hyperparams or {})
    sample_rate = int(hp.get("sample_rate", 16000))
    max_duration_sec = float(hp.get("max_duration_sec", 5.0))
    max_steps = int(hp.get("max_steps", 100))
    batch_size = int(hp.get("per_device_train_batch_size", hp.get("batch_size", 8)))
    lr = float(hp.get("learning_rate", 3e-5))
    val_ratio = float(hp.get("val_ratio", 0.2))

    records, base_dir = _load_audio_manifest(cfg.dataset_path)
    if len(records) < 2:
        raise ValueError("audio_cls requires at least 2 audio samples")

    labels_sorted = sorted({str(r["label"]) for r in records})
    label2id = {lbl: idx for idx, lbl in enumerate(labels_sorted)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    rng = np.random.default_rng(cfg.seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    val_size = max(1, min(len(records) - 1, int(round(len(records) * val_ratio))))
    val_records = [records[int(i)] for i in indices[:val_size]]
    train_records = [records[int(i)] for i in indices[val_size:]]

    feature_extractor = AutoFeatureExtractor.from_pretrained(cfg.model_id)
    model = AutoModelForAudioClassification.from_pretrained(
        cfg.model_id,
        num_labels=len(labels_sorted),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    max_len_samples = int(sample_rate * max_duration_sec)

    class _AudioClsDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = self.items[idx]
            raw_path = Path(str(rec.get("audio_path") or rec["audio"]))
            if not raw_path.is_absolute():
                raw_path = base_dir / raw_path
            wav = _load_waveform(raw_path, sample_rate).numpy()
            if len(wav) > max_len_samples:
                wav = wav[:max_len_samples]
            return {"waveform": wav, "label": label2id[str(rec["label"])]}

    def _collate_cls(items: list[dict[str, Any]]) -> dict[str, Any]:
        wavs = [it["waveform"] for it in items]
        batch = feature_extractor(
            wavs,
            sampling_rate=sample_rate,
            max_length=max_len_samples,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([it["label"] for it in items], dtype=torch.long)
        return dict(batch)

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, y_true = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": float(np.mean(preds == y_true))}

    stop_flag = {"preempted": False}
    bridge_cb = _build_trainer_callback(cb, max_steps=max_steps, stop_flag=stop_flag)
    has_cuda = torch.cuda.is_available()

    train_args = TrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        logging_steps=max(1, int(hp.get("logging_steps", 10))),
        save_steps=max(1, int(hp.get("save_steps", max(10, max_steps // 2)))),
        save_total_limit=int(hp.get("save_total_limit", 2)),
        fp16=has_cuda and not torch.cuda.is_bf16_supported(),
        bf16=has_cuda and torch.cuda.is_bf16_supported(),
        remove_unused_columns=False,
        report_to=[],
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=_AudioClsDataset(train_records),
        eval_dataset=_AudioClsDataset(val_records),
        data_collator=_collate_cls,
        compute_metrics=_compute_metrics,
        callbacks=[bridge_cb],
    )

    t0 = time.monotonic()
    train_output = trainer.train(resume_from_checkpoint=cfg.resume_dir or None)
    eval_metrics = trainer.evaluate() if not stop_flag["preempted"] else {}
    elapsed_sec = max(time.monotonic() - t0, 1e-6)

    trainer.save_model(str(final_dir))
    feature_extractor.save_pretrained(str(final_dir))
    final_step = int(trainer.state.global_step)
    metrics: dict[str, Any] = {
        **dict(train_output.metrics or {}),
        **{k: v for k, v in eval_metrics.items() if isinstance(v, (int, float, str, bool))},
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "sample_rate": sample_rate,
        "num_labels": len(labels_sorted),
        "train_samples": len(train_records),
        "val_samples": len(val_records),
        "final_step": final_step,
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


def _train_tts_clone(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn.functional as F
    import torchaudio
    from transformers import AutoModelForTextToSpectrogram, AutoProcessor

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for tts_clone (manifest with audio_path and text)")

    hp = dict(cfg.hyperparams or {})
    sample_rate = int(hp.get("sample_rate", 16000))
    max_steps = int(hp.get("max_steps", 50))
    lr = float(hp.get("learning_rate", 1e-5))
    n_mels = int(hp.get("n_mels", 80))

    records, base_dir = _load_audio_manifest(cfg.dataset_path)
    if not records:
        raise ValueError("TTS cloning manifest is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_mels=n_mels)

    # Extract reference speaker acoustic profile across reference clips
    speaker_vecs: list[Any] = []
    processed_items: list[dict[str, Any]] = []
    for rec in records:
        raw_path = Path(str(rec.get("audio_path") or rec["audio"]))
        if not raw_path.is_absolute():
            raw_path = base_dir / raw_path
        wav = _load_waveform(raw_path, sample_rate)
        mel = torch.log(mel_transform(wav).clamp(min=1e-5))  # [n_mels, frames]
        speaker_vecs.append(mel.mean(dim=-1))
        processed_items.append({"mel": mel.transpose(0, 1), "text": str(rec.get("text") or "")})

    speaker_embedding = torch.stack(speaker_vecs, dim=0).mean(dim=0)  # [n_mels]
    speaker_emb_path = final_dir / "speaker_embedding.pt"
    torch.save({"speaker_embedding": speaker_embedding, "sample_rate": sample_rate, "n_mels": n_mels}, speaker_emb_path)

    processor = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForTextToSpectrogram.from_pretrained(cfg.model_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Project acoustic embedding to model speaker_embedding_dim if present
    spk_dim = int(getattr(model.config, "speaker_embedding_dim", 512))
    spk_vec = F.interpolate(
        speaker_embedding.view(1, 1, -1),
        size=spk_dim,
        mode="linear",
        align_corners=False,
    ).view(1, spk_dim).to(device)

    t0 = time.monotonic()
    completed_steps = 0
    preempted = False
    last_loss = 0.0
    model.train()

    for step in range(1, max_steps + 1):
        if cb.should_stop():
            preempted = True
            break
        item = processed_items[(step - 1) % len(processed_items)]
        inputs = processor(text=item["text"], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        labels = item["mel"].unsqueeze(0).to(device)
        # Ensure frame count matches reduction factor if configured
        red = int(getattr(model.config, "reduction_factor", 2))
        if labels.shape[1] % red != 0:
            labels = labels[:, : labels.shape[1] - (labels.shape[1] % red), :]
        if labels.shape[1] == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, speaker_embeddings=spk_vec, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        last_loss = float(loss.item())
        completed_steps = step
        if step == 1 or step % max(1, int(hp.get("logging_steps", 10))) == 0 or step == max_steps:
            cb.report_step(step, max_steps, loss=round(last_loss, 6), metrics={"tts_loss": round(last_loss, 6)})

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    speaker_profile = {
        "model_id": cfg.model_id,
        "sample_rate": sample_rate,
        "num_reference_clips": len(records),
        "speaker_embedding_dim": spk_dim,
    }
    profile_path = atomic_write_json(final_dir / "speaker_profile.json", speaker_profile)
    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "sample_rate": sample_rate,
        "num_reference_clips": len(records),
        "final_step": completed_steps,
        "train_loss": round(last_loss, 6),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_steps, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_steps,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir), str(speaker_emb_path), str(profile_path)],
        throughput=round(completed_steps / elapsed_sec, 4),
        throughput_unit="steps/sec",
    )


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
        import torchaudio  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise missing_dep_error(exc.name or "torchaudio/transformers", "audio") from None

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if cfg.task_type in ("whisper_asr_lora", "whisper_asr_ft"):
        return _train_whisper_asr(cfg, out_dir, final_dir, cb)
    if cfg.task_type == "audio_cls":
        return _train_audio_cls(cfg, out_dir, final_dir, cb)
    return _train_tts_clone(cfg, out_dir, final_dir, cb)
