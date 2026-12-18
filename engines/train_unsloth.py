# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from huggingface_hub import CommitOperationAdd, HfApi, HfFileSystem, hf_hub_download
except ImportError:
    CommitOperationAdd = HfApi = HfFileSystem = hf_hub_download = None  # type: ignore[assignment]
from worker_wrapper import ZClipGuard, run_resilient_job, sha256_file


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _parse_int_cfg(config: dict[str, Any], key: str, default: int, *, min_val: int | None = None) -> int:
    raw = config.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be an integer, got bool {raw!r}")
    if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
        raise ValueError(f"{key} must be an integer, got {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer, got {raw!r}") from exc
    if min_val is not None and val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


def _parse_float_cfg(
    config: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    raw = config.get(key, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite number, got bool {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{key} must be finite, got {raw!r}")
    if strictly_positive and val <= 0:
        raise ValueError(f"{key} must be > 0, got {val}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{key} must be >= {min_val}, got {val}")
    return val


def _normalize_posix_path(path_str: str) -> str:
    return path_str.replace("\\", "/")


def _retry_hf_call(fn: Callable[[], Any], label: str, max_attempts: int = 3, base_delay: float = 2.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            is_transient_val_err = isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
            if (isinstance(exc, ValueError) and not is_transient_val_err) or status in (401, 403, 404):
                raise
            if attempt < max_attempts:
                delay = min(30.0, base_delay * (2 ** (attempt - 1)))
                print(
                    f"[train_unsloth] {label} failed (attempt {attempt}/{max_attempts}): {exc}; retrying in {delay:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class UnslothQLoRATrainer:

    def __init__(self) -> None:
        self.initialized = False
        self.is_smoke = False
        self.using_peft_fallback = False
        self.model: Any = None
        self.tokenizer: Any = None
        self.optimizer: Any = None
        self.scaler: Any = None
        self.use_fp16_scaler = False
        self._scaler_overflows = 0
        self.zclip = ZClipGuard()
        self.dataset: list[dict[str, str]] = []
        self.dataset_sha256: str = ""
        self.effective_lr: float | None = None
        self._weight_decay: float = 0.01
        self.device = "cuda"
        self._pending_ckpt: Path | None = None

    def prepare(self, config: dict[str, Any]) -> int:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.dataset_sha256 = ""
            return 100
        self._load_dataset(config)
        return len(self.dataset)

    def _torch_load_cpu(self, path: Path) -> Any:
        import torch
        try:
            return torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to safely load checkpoint state from {path} with weights_only=True: {exc}"
            ) from exc

    def _reapply_optimizer_hparams(self) -> None:
        if self.optimizer is None:
            return
        for pg in self.optimizer.param_groups:
            if self.effective_lr is not None:
                pg["lr"] = self.effective_lr
            pg["weight_decay"] = self._weight_decay

    def _apply_opt_state(self, opt_path: Path) -> None:
        import torch
        state_blob = self._torch_load_cpu(opt_path)
        if isinstance(state_blob, dict) and "optimizer" in state_blob:
            self.optimizer.load_state_dict(state_blob["optimizer"])
            if state_blob.get("scaler") and self.scaler is not None and self.scaler.is_enabled():
                try:
                    self.scaler.load_state_dict(state_blob["scaler"])
                except Exception as exc:
                    print(f"[train_unsloth] Warning: failed to restore scaler state: {exc}", file=sys.stderr, flush=True)
            if "rng_cpu" in state_blob:
                try:
                    torch.set_rng_state(state_blob["rng_cpu"])
                except Exception as exc:
                    print(f"[train_unsloth] Warning: failed to restore CPU RNG state: {exc}", file=sys.stderr, flush=True)
            if "rng_cuda" in state_blob and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state(state_blob["rng_cuda"])
                except Exception as exc:
                    print(f"[train_unsloth] Warning: failed to restore CUDA RNG state: {exc}", file=sys.stderr, flush=True)
            if "rng_py" in state_blob:
                try:
                    random.setstate(state_blob["rng_py"])
                except Exception as exc:
                    print(f"[train_unsloth] Warning: failed to restore Python RNG state: {exc}", file=sys.stderr, flush=True)
            if "zclip_history" in state_blob and isinstance(state_blob["zclip_history"], list):
                try:
                    restored = [
                        float(x) for x in state_blob["zclip_history"]
                        if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))
                    ]
                    self.zclip.history.clear()
                    self.zclip.history.extend(restored)
                except Exception as exc:
                    print(f"[train_unsloth] Warning: failed to restore ZClipGuard history: {exc}", file=sys.stderr, flush=True)
        else:
            self.optimizer.load_state_dict(state_blob)
        self._reapply_optimizer_hparams()

    def _validate_lora_load(self, state: dict[str, Any], ckpt_label: Any) -> None:
        ckpt_lora_keys = {k for k in state if "lora_" in k}
        result = self.model.load_state_dict(state, strict=False)
        missing_lora = [k for k in getattr(result, "missing_keys", ()) if "lora_" in k]
        unexpected_lora = [k for k in getattr(result, "unexpected_keys", ()) if "lora_" in k]
        matched_lora = ckpt_lora_keys - set(unexpected_lora)
        if not matched_lora:
            raise RuntimeError(
                f"Resume checkpoint {ckpt_label} matched zero lora_ keys "
                f"(missing={len(missing_lora)}, unexpected={len(unexpected_lora)})"
            )
        if missing_lora or unexpected_lora:
            raise RuntimeError(
                f"Resume checkpoint {ckpt_label} LoRA key mismatch: "
                f"missing_lora={missing_lora}, unexpected_lora={unexpected_lora}"
            )

    def _setup(self, config: dict[str, Any]) -> None:
        if self.initialized:
            return
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.initialized = True
            return

        import torch

        seed_raw = config.get("seed")
        if seed_raw is not None:
            seed_val = _parse_int_cfg(config, "seed", 42)
            random.seed(seed_val)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)
        else:
            seed_val = 42

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model_id = config.get("model_id", "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
        max_seq_len = _parse_int_cfg(config, "seq_len", 1024, min_val=2)
        lora_r = _parse_int_cfg(config, "lora_r", 16, min_val=1)
        lr = _parse_float_cfg(config, "lr", 2e-4, strictly_positive=True)
        weight_decay = _parse_float_cfg(config, "weight_decay", 0.01, min_val=0.0)

        if config.get("mup_lr_prescaled"):
            mup_mult = 1.0
        else:
            raw_mup = config.get("mup_width_mult", 1.0)
            if raw_mup is None or isinstance(raw_mup, bool):
                raise ValueError(f"mup_width_mult must be a finite positive number, got {raw_mup!r}")
            mup_mult = float(raw_mup)
            if not math.isfinite(mup_mult) or mup_mult <= 0:
                raise ValueError(f"mup_width_mult must be finite and > 0, got {mup_mult!r}")
        effective_lr = lr / mup_mult
        self.effective_lr = effective_lr
        self._weight_decay = weight_decay
        config["effective_lr"] = effective_lr

        try:
            from unsloth import FastLanguageModel

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_id,
                max_seq_length=max_seq_len,
                load_in_4bit=True,
                dtype=None,
            )
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                use_gradient_checkpointing="unsloth",
                random_state=seed_val,
            )
        except (ImportError, OSError, RuntimeError) as exc:
            self.model = None
            self.tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"[train_unsloth] Unsloth unavailable ({type(exc).__name__}: {exc}); falling back to PEFT.",
                file=sys.stderr,
                flush=True,
            )
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.using_peft_fallback = True
            if self.device == "cuda":
                try:
                    from liger_kernel.transformers import apply_liger_kernel_to_qwen2
                    low_mid = str(model_id).lower()
                    if "qwen2" in low_mid and "vl" not in low_mid and "qwen3" not in low_mid:
                        apply_liger_kernel_to_qwen2()
                except Exception as liger_exc:
                    print(
                        f"[train_unsloth] Warning: Liger kernel unavailable/failed ({type(liger_exc).__name__}: {liger_exc}); continuing without Liger.",
                        file=sys.stderr,
                        flush=True,
                    )

            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            use_bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported()
            fallback_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if self.device == "cuda" else torch.float32
            load_kwargs: dict[str, Any] = {
                "torch_dtype": fallback_dtype,
                "device_map": {"": self.device} if self.device == "cuda" else None,
            }
            if self.device == "cuda":
                try:
                    from transformers import AutoConfig, BitsAndBytesConfig
                    base_cfg = AutoConfig.from_pretrained(model_id)
                    if getattr(base_cfg, "quantization_config", None) is None:
                        load_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=fallback_dtype,
                        )
                except Exception as bnb_exc:
                    print(
                        f"[train_unsloth] Warning: BitsAndBytesConfig setup failed ({type(bnb_exc).__name__}: {bnb_exc}); loading without 4-bit quantization.",
                        file=sys.stderr,
                        flush=True,
                    )
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            is_kbit = bool(getattr(base, "is_loaded_in_4bit", False) or getattr(base, "is_loaded_in_8bit", False))
            if is_kbit:
                base = prepare_model_for_kbit_training(base)
            else:
                if hasattr(base, "config"):
                    base.config.use_cache = False
                if hasattr(base, "gradient_checkpointing_enable"):
                    base.gradient_checkpointing_enable()
                if hasattr(base, "enable_input_require_grads"):
                    base.enable_input_require_grads()
                if getattr(base, "hf_device_map", None) is None:
                    base.to(self.device)
            peft_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.model = get_peft_model(base, peft_cfg)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_fp16_scaler = bool(self.device == "cuda" and not torch.cuda.is_bf16_supported())
        self.use_fp16_scaler = use_fp16_scaler
        if use_fp16_scaler:
            for p in self.model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=effective_lr,
            weight_decay=weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if self.device == "cuda" else None

        if not self.dataset:
            self._load_dataset(config)
        if self._pending_ckpt is not None and self._pending_ckpt.exists():
            from safetensors.torch import load_file
            state = load_file(str(self._pending_ckpt))
            self._validate_lora_load(state, self._pending_ckpt)
            opt_path = Path(f"{self._pending_ckpt}.opt.pt")
            if opt_path.exists():
                self._apply_opt_state(opt_path)
                opt_path.unlink(missing_ok=True)
            self._pending_ckpt.unlink(missing_ok=True)
            self._pending_ckpt = None
        self.initialized = True

    def _resolve_dataset_path(self, path_or_uri: str) -> Path:
        norm = _normalize_posix_path(path_or_uri)
        if norm.startswith("hf://"):
            if HfFileSystem is None or hf_hub_download is None:
                raise RuntimeError("huggingface_hub is required to resolve hf:// dataset paths")
            tok = os.environ.get("HF_TOKEN") or None
            resolved = HfFileSystem(token=tok).resolve_path(norm)
            return Path(
                hf_hub_download(
                    repo_id=resolved.repo_id,
                    filename=resolved.path_in_repo,
                    repo_type=resolved.repo_type,
                    revision=resolved.revision,
                    token=tok,
                )
            )
        return Path(norm)

    def _load_dataset(self, config: dict[str, Any]) -> None:
        ds_path = config.get("dataset_path")
        if ds_path:
            p = self._resolve_dataset_path(str(ds_path))
            if not p.exists():
                if not (self.is_smoke or config.get("allow_dummy")):
                    raise FileNotFoundError(f"dataset_path not found: {ds_path}")
                print(
                    f"[train_unsloth] WARNING: explicit dataset_path not found ({ds_path}); falling back to dummy dataset because allow_dummy/smoke is enabled!",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                if not rows:
                    raise ValueError(f"dataset_path is empty: {ds_path}")
                self.dataset = rows
                self.dataset_sha256 = sha256_file(p)
                return
        elif not (self.is_smoke or config.get("allow_dummy")):
            raise ValueError("dataset_path is required unless smoke mode or allow_dummy is enabled")

        self.dataset = [
            {"text": f"Question: Solve x + {i} = {i * 2}. Answer: x = {i}."} for i in range(1, 1001)
        ]
        self.dataset_sha256 = hashlib.sha256(
            json.dumps(self.dataset, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _append_eos(self, text: str) -> str:
        eos = getattr(self.tokenizer, "eos_token", None)
        if eos and not text.endswith(eos):
            return text + eos
        return text

    def train_step(self, config: dict[str, Any], step: int, batch_indices: list[int]) -> tuple[float, float]:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            return 1.0 / (step + 1), 0.5

        import torch

        self._setup(config)
        self.model.train()
        max_seq_len = _parse_int_cfg(config, "seq_len", 1024, min_val=2)
        micro_bs = _parse_int_cfg(config, "micro_batch_size", 1, min_val=1)
        oom_exc_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)

        # Pre-tokenize micro-batches on CPU to compute exact valid shifted token weights.
        micro_batches: list[tuple[Any, Any, int]] = []
        total_valid_tokens = 0
        for start in range(0, len(batch_indices), micro_bs):
            chunk_idx = batch_indices[start : start + micro_bs]
            texts = [self._append_eos(str(self.dataset[i % len(self.dataset)]["text"])) for i in chunk_idx]
            enc_cpu = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            )
            labels_cpu = enc_cpu["input_ids"].clone()
            if "attention_mask" in enc_cpu:
                labels_cpu[enc_cpu["attention_mask"] == 0] = -100
            valid_tokens = int((labels_cpu[:, 1:] != -100).sum().item()) if labels_cpu.shape[1] >= 2 else 0
            if valid_tokens <= 0:
                continue
            micro_batches.append((enc_cpu, labels_cpu, valid_tokens))
            total_valid_tokens += valid_tokens

        if total_valid_tokens <= 0 or not micro_batches:
            raise RuntimeError(f"No valid shifted tokens (>= 2 tokens per sample) at step {step}")

        stepped = False
        max_scaler_overflows = 20
        for _ov_attempt in range(max_scaler_overflows + 1):
            self.optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0

            for enc_cpu, labels_cpu, valid_tokens in micro_batches:
                weight = valid_tokens / total_valid_tokens
                enc = enc_cpu.to(self.device)
                labels = labels_cpu.to(self.device)
                enc["labels"] = labels
                out = None
                loss = None
                try:
                    if self.device == "cuda":
                        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out = self.model(**enc)
                            if out.loss is None:
                                raise RuntimeError(f"Model returned loss=None at step {step}")
                            loss = out.loss * weight
                    else:
                        out = self.model(**enc)
                        if out.loss is None:
                            raise RuntimeError(f"Model returned loss=None at step {step}")
                        loss = out.loss * weight
                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    total_loss += float(loss.detach().cpu())
                except Exception as exc:
                    if oom_exc_type is not None and isinstance(exc, oom_exc_type):
                        del out, loss, enc, labels
                        self.optimizer.zero_grad(set_to_none=True)
                        if hasattr(torch, "cuda") and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise oom_exc_type(
                            f"CUDA out of memory at step {step} "
                            f"(seq_len={max_seq_len}, micro_bs={micro_bs}): {exc}"
                        ) from exc
                    raise
                finally:
                    out = None
                    loss = None
                    enc = None
                    labels = None

            scaler_active = bool(self.scaler is not None and self.scaler.is_enabled())
            if scaler_active:
                self.scaler.unscale_(self.optimizer)

            gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
            if not math.isfinite(total_loss) and not (scaler_active and self.use_fp16_scaler):
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite forward loss at step {step}: loss={total_loss}")
            if scaler_active and self.use_fp16_scaler and (not math.isfinite(total_loss) or not math.isfinite(gnorm)):
                self._scaler_overflows += 1
                self.optimizer.zero_grad(set_to_none=True)
                new_scale = max(2.0 ** -10, self.scaler.get_scale() * self.scaler.get_backoff_factor())
                self.scaler.update(new_scale=new_scale)
                growth_tracker = getattr(self.scaler, "_growth_tracker", None)
                if growth_tracker is not None and hasattr(growth_tracker, "fill_"):
                    growth_tracker.fill_(0)
                if not math.isfinite(total_loss) and _ov_attempt >= 2:
                    raise RuntimeError(
                        f"Non-finite forward loss persisted after GradScaler retries at step {step}: loss={total_loss}"
                    )
                if self._scaler_overflows <= max_scaler_overflows:
                    continue
                if not math.isfinite(total_loss):
                    raise RuntimeError(f"Non-finite forward loss persisted after GradScaler retries at step {step}: loss={total_loss}")
                raise RuntimeError(f"Repeated FP16 GradScaler overflow at step {step}: loss={total_loss}")

            self._scaler_overflows = 0
            stepped = True
            break
        if not stepped:
            raise RuntimeError(f"GradScaler overflow persisted after retries at step {step}")
        if not math.isfinite(total_loss) or not math.isfinite(gnorm):
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError(f"Non-finite step {step}: loss={total_loss}, gnorm={gnorm}")
        ok, z_score = self.zclip.check(gnorm)
        if not ok:
            self.optimizer.zero_grad(set_to_none=True)
            if scaler_active:
                self.scaler.update(new_scale=self.scaler.get_scale())
            raise RuntimeError(f"Pre-step ZClip guardrail trip at step {step}: loss={total_loss}, gnorm={gnorm}, z={z_score:.2f}")

        if scaler_active:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        return total_loss, gnorm

    def save_ckpt(self, local_path: Path, step: int) -> None:
        if self.is_smoke:
            local_path.write_bytes(f"smoke-step-{step}".encode("utf-8"))
            return
        if not self.initialized:
            raise RuntimeError("Cannot save checkpoint before trainer is initialized")
        import torch
        from safetensors.torch import save_file

        lora_state = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items() if "lora_" in k}
        if not lora_state:
            raise RuntimeError("No lora_ parameters found; refusing to save empty checkpoint")

        meta = {"step": str(step), "dataset_len": str(len(self.dataset))}
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_opt: Path | None = None
        tmp_local: Path | None = None
        opt_path = Path(f"{local_path}.opt.pt")
        try:
            if self.optimizer is not None:
                blob: dict[str, Any] = {
                    "optimizer": self.optimizer.state_dict(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_py": random.getstate(),
                    "zclip_history": list(self.zclip.history),
                }
                if torch.cuda.is_available():
                    blob["rng_cuda"] = torch.cuda.get_rng_state()
                if self.scaler is not None and self.scaler.is_enabled():
                    blob["scaler"] = self.scaler.state_dict()
                fd_opt, tmp_opt_name = tempfile.mkstemp(dir=local_path.parent, prefix=f".{opt_path.name}.", suffix=".tmp")
                os.close(fd_opt)
                tmp_opt = Path(tmp_opt_name)
                torch.save(blob, str(tmp_opt))
                meta["opt_sha256"] = sha256_file(tmp_opt)

            fd_local, tmp_local_name = tempfile.mkstemp(dir=local_path.parent, prefix=f".{local_path.name}.", suffix=".tmp")
            os.close(fd_local)
            tmp_local = Path(tmp_local_name)
            save_file(lora_state, str(tmp_local), metadata=meta)
            if tmp_opt is not None:
                os.replace(tmp_opt, opt_path)
                tmp_opt = None
            os.replace(tmp_local, local_path)
            tmp_local = None
        except BaseException:
            if tmp_opt is not None:
                tmp_opt.unlink(missing_ok=True)
            if tmp_local is not None:
                tmp_local.unlink(missing_ok=True)
            raise

    def _download_hf_verified(
        self,
        *,
        repo_id: str,
        filename: str,
        hf_token: str,
        expected_sha: str,
        uri_label: str,
    ) -> Path:
        assert hf_hub_download is not None
        for attempt in range(2):
            kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "filename": filename,
                "repo_type": "model",
                "token": hf_token,
            }
            if attempt > 0:
                kwargs["force_download"] = True
            try:
                downloaded = Path(hf_hub_download(**kwargs))
            except TypeError:
                if attempt > 0:
                    raise RuntimeError(f"SHA-256 mismatch on {uri_label}")
                raise
            if not downloaded.exists():
                raise RuntimeError(f"Downloaded file missing for {uri_label}")
            if sha256_file(downloaded) == expected_sha:
                return downloaded
            if attempt == 0:
                try:
                    downloaded.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            raise RuntimeError(f"SHA-256 mismatch on {uri_label}")
        raise RuntimeError(f"SHA-256 mismatch on {uri_label}")

    def load_ckpt(self, uri: str, expected_sha: str, dst: Path) -> None:
        if self.is_smoke:
            return

        repo_id = _require_env("HF_CKPT_REPO")
        hf_token = _require_env("HF_TOKEN")
        prefix = f"hf://{repo_id}/"
        if not uri.startswith(prefix):
            raise RuntimeError(f"Unsupported checkpoint URI for {repo_id}: {uri}")
        rel = uri[len(prefix):]
        if (
            not rel
            or rel.startswith("/")
            or rel.startswith("\\")
            or "\\" in rel
            or ".." in PurePosixPath(rel).parts
        ):
            raise RuntimeError(f"Invalid checkpoint relative path: {rel!r}")
        if hf_hub_download is None:
            raise RuntimeError("huggingface_hub is required to download checkpoints")
        from safetensors import safe_open
        from safetensors.torch import load_file

        downloaded = self._download_hf_verified(
            repo_id=repo_id,
            filename=rel,
            hf_token=hf_token,
            expected_sha=expected_sha,
            uri_label=uri,
        )

        try:
            with safe_open(str(downloaded), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                expected_opt_sha = meta.get("opt_sha256", "")
        except Exception as meta_exc:
            try:
                downloaded.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(f"Failed to read safetensors metadata for {uri}: {meta_exc}") from meta_exc

        opt_downloaded: Path | None = None
        if expected_opt_sha:
            try:
                opt_downloaded = self._download_hf_verified(
                    repo_id=repo_id,
                    filename=f"{rel}.opt.pt",
                    hf_token=hf_token,
                    expected_sha=expected_opt_sha,
                    uri_label=f"{uri}.opt.pt",
                )
            except RuntimeError:
                raise
            except Exception as opt_exc:
                raise RuntimeError(f"Missing required opt sidecar {uri}.opt.pt: {opt_exc}") from opt_exc
            if not opt_downloaded.exists():
                raise RuntimeError(f"Missing required opt sidecar {uri}.opt.pt")

        if self.initialized:
            state = load_file(str(downloaded))
            self._validate_lora_load(state, downloaded)
            if opt_downloaded is not None and opt_downloaded.exists() and self.optimizer is not None:
                self._apply_opt_state(opt_downloaded)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            resume_copy = dst.parent / f"{dst.name}.pending.safetensors"
            pending_opt = Path(f"{resume_copy}.opt.pt")
            pending_opt.unlink(missing_ok=True)
            shutil.copyfile(downloaded, resume_copy)
            if opt_downloaded is not None and opt_downloaded.exists():
                shutil.copyfile(opt_downloaded, pending_opt)
            self._pending_ckpt = resume_copy

    def eval_val(self, config: dict[str, Any]) -> float | None:
        if self.is_smoke or config.get("model_id") == "smoke-test":
            return None
        val_path = config.get("val_dataset_path")
        if not val_path:
            return None
        if not self.initialized:
            self._setup(config)
        if not self.initialized:
            return None
        resolved_val = self._resolve_dataset_path(str(val_path))
        if not resolved_val.exists():
            print(
                f"[train_unsloth] eval_val: val_dataset_path does not exist: {val_path}",
                file=sys.stderr,
                flush=True,
            )
            return None
        import torch

        rows = [json.loads(ln) for ln in resolved_val.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if not rows:
            return None
        max_seq_len = _parse_int_cfg(config, "seq_len", 1024, min_val=2)
        max_eval_samples = _parse_int_cfg(config, "eval_max_samples", 64, min_val=1)
        self.model.eval()
        losses: list[float] = []
        weighted_loss_sum = 0.0
        total_eval_tokens = 0
        skipped_none = 0
        skipped_nonfinite = 0
        try:
            amp_dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.inference_mode():
                for r in rows[:max_eval_samples]:
                    enc = self.tokenizer(
                        [self._append_eos(str(r["text"]))],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq_len,
                    ).to(self.device)
                    labels = enc["input_ids"].clone()
                    if "attention_mask" in enc:
                        labels[enc["attention_mask"] == 0] = -100
                    valid_tokens = int((labels[:, 1:] != -100).sum().item()) if labels.shape[1] >= 2 else 0
                    if valid_tokens <= 0:
                        continue
                    enc["labels"] = labels
                    if self.device == "cuda":
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            out = self.model(**enc)
                    else:
                        out = self.model(**enc)
                    if out.loss is None:
                        skipped_none += 1
                        continue
                    v = float(out.loss.detach().cpu())
                    if math.isfinite(v):
                        losses.append(v)
                        weighted_loss_sum += v * valid_tokens
                        total_eval_tokens += valid_tokens
                    else:
                        skipped_nonfinite += 1
        finally:
            self.model.train()
        if skipped_none:
            print(
                f"[train_unsloth] eval_val skipped {skipped_none} sample(s) with loss=None.",
                file=sys.stderr,
                flush=True,
            )
        if skipped_nonfinite:
            print(
                f"[train_unsloth] eval_val skipped {skipped_nonfinite} sample(s) with non-finite loss (NaN/Inf).",
                file=sys.stderr,
                flush=True,
            )
        if skipped_nonfinite or skipped_none or not losses or total_eval_tokens <= 0:
            return None
        mean_loss = weighted_loss_sum / total_eval_tokens
        if not math.isfinite(mean_loss):
            return None
        clamped_loss = max(0.0, min(mean_loss, 20.0))
        return round(math.exp(-clamped_loss), 4)


def _content_addressed_remote_key(remote_key: str, digest: str) -> str:
    norm_key = _normalize_posix_path(remote_key).lstrip("/")
    short_hash = digest[:12]
    if short_hash in norm_key:
        return norm_key
    if norm_key.endswith(".safetensors"):
        return f"{norm_key[:-len('.safetensors')]}_{short_hash}.safetensors"
    return f"{norm_key}_{short_hash}"


def run_qlora_worker(backend: str = "local_4060", max_wall_seconds: int = 34200, job_id: str | None = None) -> None:
    if HfApi is None or CommitOperationAdd is None:
        raise RuntimeError("huggingface_hub is required to run QLoRA worker uploads")
    trainer = UnslothQLoRATrainer()
    api = HfApi(token=_require_env("HF_TOKEN"))
    repo_id = _require_env("HF_CKPT_REPO")

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        digest = sha256_file(local_path)
        ca_key = _content_addressed_remote_key(remote_key, digest)
        opt_path = Path(f"{local_path}.opt.pt")
        if opt_path.exists():
            _retry_hf_call(
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="model",
                    commit_message=f"ckpt {ca_key}",
                    operations=[
                        CommitOperationAdd(path_in_repo=f"ckpts/{ca_key}", path_or_fileobj=str(local_path)),
                        CommitOperationAdd(path_in_repo=f"ckpts/{ca_key}.opt.pt", path_or_fileobj=str(opt_path)),
                    ],
                ),
                label="create_commit",
                max_attempts=3,
            )
        else:
            if not trainer.is_smoke:
                from safetensors import safe_open
                with safe_open(str(local_path), framework="pt", device="cpu") as sf:
                    meta = sf.metadata() or {}
                if meta.get("opt_sha256"):
                    raise FileNotFoundError(
                        f"Missing required optimizer sidecar {opt_path} (expected opt_sha256={meta['opt_sha256']})"
                    )
            _retry_hf_call(
                lambda: api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=f"ckpts/{ca_key}",
                    repo_id=repo_id,
                    repo_type="model",
                ),
                label="upload_file",
                max_attempts=3,
            )
        return f"hf://{repo_id}/ckpts/{ca_key}"

    run_kwargs: dict[str, Any] = {
        "backend": backend,
        "worker_instance_id": f"{backend}-{socket.gethostname()}-{os.getpid()}",
        "train_step_fn": trainer.train_step,
        "save_ckpt_fn": trainer.save_ckpt,
        "upload_ckpt_fn": upload_ckpt,
        "load_ckpt_fn": trainer.load_ckpt,
        "init_fn": trainer.prepare,
        "eval_fn": trainer.eval_val,
        "job_id": job_id,
        "max_wall_seconds": max_wall_seconds,
        "engine": "llm",
    }
    sig_params = inspect.signature(run_resilient_job).parameters
    if "dataset_sha256_fn" in sig_params:
        run_kwargs["dataset_sha256_fn"] = lambda: trainer.dataset_sha256
    run_resilient_job(**run_kwargs)


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "local_4060"
    run_qlora_worker(backend=be)
