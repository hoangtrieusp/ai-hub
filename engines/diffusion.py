# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Diffusion image generation engine (SDXL LoRA, FLUX LoRA, DreamBooth, ControlNet)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "sdxl_lora",
    "flux_lora",
    "dreambooth",
    "controlnet",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for diffusion engine")
    if not spec.model_id:
        raise ValueError("model_id is required for diffusion engine")


def _load_image_caption_records(
    dataset_path: str,
    default_prompt: str,
    require_conditioning: bool = False,
) -> list[dict[str, Any]]:
    root = Path(dataset_path)
    if not root.exists():
        raise FileNotFoundError(f"Diffusion dataset path not found: {dataset_path}")

    records: list[dict[str, Any]] = []
    if root.is_file() and root.suffix.lower() == ".jsonl":
        base_dir = root.parent
        for line in root.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_p = Path(str(rec.get("image") or rec.get("file_name")))
            if not img_p.is_absolute():
                img_p = base_dir / img_p
            cond_raw = rec.get("conditioning_image") or rec.get("control_image")
            cond_p = None
            if cond_raw:
                cond_p = Path(str(cond_raw))
                if not cond_p.is_absolute():
                    cond_p = base_dir / cond_p
            records.append(
                {
                    "image": img_p,
                    "prompt": str(rec.get("text") or rec.get("prompt") or default_prompt),
                    "conditioning_image": cond_p,
                }
            )
    elif root.is_dir():
        meta_file = root / "metadata.jsonl"
        if meta_file.is_file():
            return _load_image_caption_records(str(meta_file), default_prompt, require_conditioning)
        cond_dir = root / "conditioning"
        for img_p in sorted(root.iterdir()):
            if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                continue
            txt_p = img_p.with_suffix(".txt")
            prompt = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else default_prompt
            cond_p = (cond_dir / img_p.name) if cond_dir.is_dir() and (cond_dir / img_p.name).is_file() else None
            records.append({"image": img_p, "prompt": prompt, "conditioning_image": cond_p})

    if not records:
        raise ValueError(f"No training images found in {dataset_path}")
    if require_conditioning:
        missing_cond = [r["image"].name for r in records if not r.get("conditioning_image")]
        if missing_cond:
            raise ValueError(
                f"ControlNet training requires conditioning images (missing for e.g. {missing_cond[:3]})"
            )
    return records


def _build_image_dataloader(
    records: list[dict[str, Any]],
    resolution: int,
    batch_size: int,
    require_conditioning: bool = False,
) -> Any:
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    img_tf = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    cond_tf = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
        ]
    )

    class _DiffusionDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = records[idx]
            item: dict[str, Any] = {
                "pixel_values": img_tf(Image.open(rec["image"]).convert("RGB")),
                "prompt": rec["prompt"],
            }
            if require_conditioning and rec.get("conditioning_image"):
                item["conditioning_pixel_values"] = cond_tf(Image.open(rec["conditioning_image"]).convert("RGB"))
            return item

    return DataLoader(_DiffusionDataset(), batch_size=batch_size, shuffle=True, drop_last=False)


def _train_flux_lora(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import diffusers
    import peft
    import torch
    import torch.nn.functional as F

    hp = dict(cfg.hyperparams or {})
    max_steps = int(hp.get("max_steps", 200))
    resolution = int(hp.get("resolution", 512))
    batch_size = int(hp.get("batch_size", 1))
    grad_accum = int(hp.get("gradient_accumulation_steps", 4))
    lr = float(hp.get("learning_rate", 1e-4))
    lora_r = int(hp.get("lora_r", 16))
    lora_alpha = int(hp.get("lora_alpha", 16))
    default_prompt = str(hp.get("instance_prompt", "a high quality photo"))

    records = _load_image_caption_records(cfg.dataset_path or "", default_prompt)
    loader = _build_image_dataloader(records, resolution=resolution, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )

    pipe = diffusers.FluxPipeline.from_pretrained(cfg.model_id, torch_dtype=weight_dtype)
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    vae = pipe.vae.to(device).eval()
    transformer = pipe.transformer.to(device)
    vae.requires_grad_(False)
    transformer.requires_grad_(False)

    lora_cfg = peft.LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=float(hp.get("lora_dropout", 0.0)),
        init_lora_weights="gaussian",
        target_modules=hp.get("target_modules") or ["to_k", "to_q", "to_v", "to_out.0"],
    )
    transformer.add_adapter(lora_cfg)
    trainable_params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=float(hp.get("weight_decay", 1e-2)))

    t0 = time.monotonic()
    global_step = 0
    accum_step = 0
    preempted = False
    last_loss = 0.0
    transformer.train()
    optimizer.zero_grad(set_to_none=True)

    data_iter = iter(loader)
    while global_step < max_steps:
        if cb.should_stop():
            preempted = True
            break
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype)
        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample()
            scaling = float(getattr(vae.config, "scaling_factor", 0.3611))
            shift = float(getattr(vae.config, "shift_factor", 0.1159))
            latents = (latents - shift) * scaling
            prompt_embeds, pooled_embeds, text_ids = pipe.encode_prompt(
                prompt=batch["prompt"],
                prompt_2=batch["prompt"],
                device=device,
            )

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        u = torch.rand((bsz,), device=device, dtype=weight_dtype)
        sigmas = u.view(bsz, 1, 1, 1)
        noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
        timesteps = (u * 1000.0).to(dtype=weight_dtype)

        packed_noisy = pipe._pack_latents(
            noisy_latents, bsz, noisy_latents.shape[1], noisy_latents.shape[2], noisy_latents.shape[3]
        )
        img_ids = pipe._prepare_latent_image_ids(
            bsz, noisy_latents.shape[2] // 2, noisy_latents.shape[3] // 2, device, weight_dtype
        )
        guidance = torch.full((bsz,), float(hp.get("guidance_scale", 3.5)), device=device, dtype=weight_dtype)
        model_pred = transformer(
            hidden_states=packed_noisy,
            timestep=timesteps / 1000.0,
            guidance=guidance if getattr(transformer.config, "guidance_embeds", False) else None,
            pooled_projections=pooled_embeds,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=img_ids,
            return_dict=False,
        )[0]
        model_pred = pipe._unpack_latents(model_pred, resolution, resolution, pipe.vae_scale_factor)
        target = noise - latents
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean") / grad_accum
        loss.backward()
        accum_step += 1

        if accum_step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            last_loss = float(loss.item() * grad_accum)
            if global_step == 1 or global_step % max(1, int(hp.get("logging_steps", 10))) == 0 or global_step == max_steps:
                cb.report_step(global_step, max_steps, loss=round(last_loss, 6), metrics={"flow_loss": round(last_loss, 6)})

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    lora_state = peft.get_peft_model_state_dict(transformer)
    if hasattr(pipe, "save_lora_weights"):
        pipe.save_lora_weights(save_directory=str(final_dir), transformer_lora_layers=lora_state)
    else:
        transformer.save_pretrained(str(final_dir))

    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "resolution": resolution,
        "max_steps": max_steps,
        "final_step": global_step,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "train_loss": round(last_loss, 6),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, global_step, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=global_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=round(global_step / elapsed_sec, 4),
        throughput_unit="steps/sec",
    )


def _train_sdxl_or_controlnet(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import diffusers
    import peft
    import torch
    import torch.nn.functional as F

    hp = dict(cfg.hyperparams or {})
    max_steps = int(hp.get("max_steps", 200))
    resolution = int(hp.get("resolution", 1024 if cfg.task_type == "sdxl_lora" else 512))
    batch_size = int(hp.get("batch_size", 1))
    grad_accum = int(hp.get("gradient_accumulation_steps", 4))
    lr = float(hp.get("learning_rate", 1e-4 if cfg.task_type == "sdxl_lora" else 1e-5))
    lora_r = int(hp.get("lora_r", 16))
    lora_alpha = int(hp.get("lora_alpha", 16))
    default_prompt = str(hp.get("instance_prompt", "a photo of sks subject"))
    is_controlnet = cfg.task_type == "controlnet"
    use_lora = cfg.task_type == "sdxl_lora" or (cfg.task_type == "dreambooth" and bool(hp.get("use_lora", True)))

    records = _load_image_caption_records(cfg.dataset_path or "", default_prompt, require_conditioning=is_controlnet)
    loader = _build_image_dataloader(
        records, resolution=resolution, batch_size=batch_size, require_conditioning=is_controlnet
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )

    pipe = diffusers.DiffusionPipeline.from_pretrained(cfg.model_id, torch_dtype=weight_dtype)
    noise_scheduler = diffusers.DDPMScheduler.from_config(pipe.scheduler.config)
    vae = pipe.vae.to(device).eval()
    unet = pipe.unet.to(device)
    vae.requires_grad_(False)

    if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
        pipe.text_encoder.to(device).eval()
        pipe.text_encoder.requires_grad_(False)
    if hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None:
        pipe.text_encoder_2.to(device).eval()
        pipe.text_encoder_2.requires_grad_(False)

    controlnet = None
    if is_controlnet:
        unet.requires_grad_(False)
        unet.eval()
        controlnet_id = hp.get("controlnet_model_id")
        if controlnet_id:
            controlnet = diffusers.ControlNetModel.from_pretrained(str(controlnet_id), torch_dtype=weight_dtype).to(device)
        else:
            controlnet = diffusers.ControlNetModel.from_unet(unet).to(device=device, dtype=weight_dtype)
        controlnet.train()
        trainable_params = list(controlnet.parameters())
    elif use_lora:
        unet.requires_grad_(False)
        lora_cfg = peft.LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=float(hp.get("lora_dropout", 0.0)),
            init_lora_weights="gaussian",
            target_modules=hp.get("target_modules") or ["to_k", "to_q", "to_v", "to_out.0"],
        )
        unet.add_adapter(lora_cfg)
        unet.train()
        trainable_params = [p for p in unet.parameters() if p.requires_grad]
    else:
        unet.requires_grad_(True)
        unet.train()
        trainable_params = list(unet.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=float(hp.get("weight_decay", 1e-2)))
    is_sdxl = hasattr(pipe, "text_encoder_2") and pipe.text_encoder_2 is not None

    t0 = time.monotonic()
    global_step = 0
    accum_step = 0
    preempted = False
    last_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    data_iter = iter(loader)
    while global_step < max_steps:
        if cb.should_stop():
            preempted = True
            break
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype)
        bsz = pixel_values.shape[0]
        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * float(getattr(vae.config, "scaling_factor", 0.18215))
            if is_sdxl:
                prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(
                    prompt=batch["prompt"],
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                add_time_ids = torch.tensor(
                    [[resolution, resolution, 0, 0, resolution, resolution]] * bsz,
                    device=device,
                    dtype=weight_dtype,
                )
                added_cond_kwargs: dict[str, Any] | None = {
                    "text_embeds": pooled_prompt_embeds,
                    "time_ids": add_time_ids,
                }
            else:
                prompt_embeds = pipe.encode_prompt(
                    prompt=batch["prompt"],
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )[0]
                added_cond_kwargs = None

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, int(noise_scheduler.config.num_train_timesteps), (bsz,), device=device, dtype=torch.long
        )
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        if is_controlnet and controlnet is not None:
            cond_imgs = batch["conditioning_pixel_values"].to(device=device, dtype=weight_dtype)
            down_samples, mid_sample = controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                controlnet_cond=cond_imgs,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                down_block_additional_residuals=down_samples,
                mid_block_additional_residual=mid_sample,
                added_cond_kwargs=added_cond_kwargs,
            ).sample
        else:
            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
            ).sample

        if getattr(noise_scheduler.config, "prediction_type", "epsilon") == "v_prediction":
            target = noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            target = noise

        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean") / grad_accum
        loss.backward()
        accum_step += 1

        if accum_step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            last_loss = float(loss.item() * grad_accum)
            if global_step == 1 or global_step % max(1, int(hp.get("logging_steps", 10))) == 0 or global_step == max_steps:
                cb.report_step(global_step, max_steps, loss=round(last_loss, 6), metrics={"mse_loss": round(last_loss, 6)})

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    if is_controlnet and controlnet is not None:
        controlnet.save_pretrained(str(final_dir))
    elif use_lora:
        lora_state = peft.get_peft_model_state_dict(unet)
        if hasattr(pipe, "save_lora_weights"):
            pipe.save_lora_weights(save_directory=str(final_dir), unet_lora_layers=lora_state)
        else:
            unet.save_pretrained(str(final_dir))
    else:
        unet.save_pretrained(str(final_dir))

    metrics = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id,
        "resolution": resolution,
        "max_steps": max_steps,
        "final_step": global_step,
        "use_lora": use_lora and not is_controlnet,
        "train_loss": round(last_loss, 6),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, global_step, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=global_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=round(global_step / elapsed_sec, 4),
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
        import diffusers  # noqa: F401
        import peft  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        raise missing_dep_error(exc.name or "diffusers/peft", "diffusion") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for diffusion engine")

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if cfg.task_type == "flux_lora":
        return _train_flux_lora(cfg, out_dir, final_dir, cb)
    return _train_sdxl_or_controlnet(cfg, out_dir, final_dir, cb)
