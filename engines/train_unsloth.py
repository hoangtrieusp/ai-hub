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


def _safe_unlink(path: Path, *, allowed_dir: Path | None = None) -> None:
    """Remove a local file only if it is not a symlink and (when specified) lives under allowed_dir."""
    try:
        if path.is_symlink():
            return
        if allowed_dir is not None:
            resolved_dir = allowed_dir.resolve()
            resolved_parent = path.parent.resolve()
            if resolved_parent != resolved_dir and resolved_dir not in resolved_parent.parents:
                return
        path.unlink(missing_ok=True)
    except OSError:
        pass


def export_merged_model(
    model: Any,
    tokenizer: Any,
    output_dir: str | Path,
    export_format: str = "hf",
) -> Path:
    """Merge LoRA adapters (when present) and export the model in HF or GGUF format."""
    fmt = str(export_format or "hf").strip().lower()
    if fmt not in ("hf", "gguf"):
        raise ValueError(f"Unsupported export_format: {export_format!r} (expected 'hf' or 'gguf')")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "gguf":
        if hasattr(model, "save_pretrained_gguf"):
            model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method="q4_k_m")
            return out_dir
        raise RuntimeError(
            "GGUF export requires Unsloth's save_pretrained_gguf() method on the model; "
            "use export_format='hf' for standard PEFT models or convert the merged HF directory with llama.cpp."
        )

    if hasattr(model, "save_pretrained_merged"):
        model.save_pretrained_merged(str(out_dir), tokenizer, save_method="merged_16bit")
        return out_dir

    target_model = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    target_model.save_pretrained(str(out_dir), safe_serialization=True)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_dir))
    return out_dir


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
        self.model_id: str = ""
        self.lora_r: int | None = None
        self.lora_alpha: int | None = None
        self.strict_resume: bool = False
        self.effective_lr: float | None = None
        self._weight_decay: float = 0.01
        self.device = "cuda"
        self._pending_ckpt: Path | None = None
        self._warned_seq_len: tuple[int, int] | None = None
        self._last_config: dict[str, Any] = {}

    def prepare(self, config: dict[str, Any]) -> int:
        self._last_config = dict(config)
        self.strict_resume = bool(config.get("strict_resume", False))
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.model_id = "smoke-test"
            self.dataset_sha256 = ""
            return 100
        if config.get("model_id") is not None:
            self.model_id = str(config["model_id"])
        if config.get("lora_r") is not None:
            self.lora_r = _parse_int_cfg(config, "lora_r", 16, min_val=1)
            self.lora_alpha = _parse_int_cfg(config, "lora_alpha", self.lora_r * 2, min_val=1)
        elif config.get("lora_alpha") is not None:
            self.lora_alpha = _parse_int_cfg(config, "lora_alpha", 32, min_val=1)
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

    def _validate_ckpt_provenance(self, meta: dict[str, str], ckpt_label: Any) -> None:
        mismatches: list[str] = []
        ckpt_ds_sha = str(meta.get("dataset_sha256", "") or "")
        if ckpt_ds_sha and self.dataset_sha256 and ckpt_ds_sha != self.dataset_sha256:
            mismatches.append(f"dataset_sha256 (ckpt={ckpt_ds_sha}, current={self.dataset_sha256})")
        ckpt_model_id = str(meta.get("model_id", "") or "")
        if ckpt_model_id and self.model_id and ckpt_model_id != self.model_id:
            mismatches.append(f"model_id (ckpt={ckpt_model_id!r}, current={self.model_id!r})")
        ckpt_lora_r = str(meta.get("lora_r", "") or "")
        if ckpt_lora_r and self.lora_r is not None and ckpt_lora_r != str(self.lora_r):
            mismatches.append(f"lora_r (ckpt={ckpt_lora_r}, current={self.lora_r})")
        ckpt_lora_alpha = str(meta.get("lora_alpha", "") or "")
        if ckpt_lora_alpha and self.lora_alpha is not None and ckpt_lora_alpha != str(self.lora_alpha):
            mismatches.append(f"lora_alpha (ckpt={ckpt_lora_alpha}, current={self.lora_alpha})")
        if mismatches:
            raise RuntimeError(
                f"Resume checkpoint {ckpt_label} provenance mismatch: {'; '.join(mismatches)}"
            )

    def _validate_lora_load(self, state: dict[str, Any], ckpt_label: Any) -> None:
        if not state:
            raise RuntimeError(f"Resume checkpoint {ckpt_label} contains no parameter tensors")
        ckpt_lora_keys = {k for k in state if "lora_" in k}
        ckpt_non_lora_keys = set(state.keys()) - ckpt_lora_keys
        result = self.model.load_state_dict(state, strict=False)
        missing_keys = list(getattr(result, "missing_keys", ()))
        unexpected_keys = list(getattr(result, "unexpected_keys", ()))
        missing_lora = [k for k in missing_keys if "lora_" in k]
        unexpected_lora = [k for k in unexpected_keys if "lora_" in k]

        if ckpt_lora_keys:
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
            unexpected_non_lora = [k for k in unexpected_keys if k in ckpt_non_lora_keys]
            if unexpected_non_lora:
                msg = (
                    f"Resume checkpoint {ckpt_label} had {len(unexpected_non_lora)} unexpected non-LoRA key(s): "
                    f"{unexpected_non_lora[:5]}"
                )
                if self.strict_resume:
                    raise RuntimeError(f"strict_resume=True: {msg}")
                print(f"[train_unsloth] WARNING: {msg}", file=sys.stderr, flush=True)
        else:
            # Full fine-tuning or non-LoRA parameter checkpoint
            matched_non_lora = ckpt_non_lora_keys - set(unexpected_keys)
            if not matched_non_lora:
                raise RuntimeError(
                    f"Resume checkpoint {ckpt_label} matched zero parameter keys "
                    f"(missing={len(missing_keys)}, unexpected={len(unexpected_keys)})"
                )
            if missing_lora:
                raise RuntimeError(
                    f"Resume checkpoint {ckpt_label} has no lora_ keys but target model expects "
                    f"{len(missing_lora)} LoRA key(s): {missing_lora[:5]}"
                )
            if unexpected_keys:
                msg = (
                    f"Resume checkpoint {ckpt_label} (non-LoRA weights) had {len(unexpected_keys)} unexpected key(s): "
                    f"{unexpected_keys[:5]}"
                )
                if self.strict_resume:
                    raise RuntimeError(f"strict_resume=True: {msg}")
                print(f"[train_unsloth] WARNING: {msg}", file=sys.stderr, flush=True)

    def _validate_max_seq_len(self, max_seq_len: int) -> int:
        model_cfg = getattr(self.model, "config", None)
        max_pos = getattr(model_cfg, "max_position_embeddings", None)
        if isinstance(max_pos, int) and not isinstance(max_pos, bool) and max_pos >= 2:
            if max_seq_len > max_pos:
                pair = (max_seq_len, max_pos)
                if self._warned_seq_len != pair:
                    self._warned_seq_len = pair
                    print(
                        f"[train_unsloth] WARNING: configured seq_len ({max_seq_len}) exceeds model "
                        f"config.max_position_embeddings ({max_pos}); clamping seq_len to {max_pos}.",
                        file=sys.stderr,
                        flush=True,
                    )
                return max_pos
        return max_seq_len

    def _should_use_autocast(self) -> bool:
        """Use explicit torch.amp.autocast only on CUDA PEFT fallback; Unsloth manages dtype=None natively."""
        return self.device == "cuda" and self.using_peft_fallback

    def _setup(self, config: dict[str, Any]) -> None:
        self._last_config = dict(config)
        self.strict_resume = bool(config.get("strict_resume", self.strict_resume))
        if self.initialized:
            return
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.model_id = "smoke-test"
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
        lora_alpha = _parse_int_cfg(config, "lora_alpha", lora_r * 2, min_val=1)
        self.model_id = str(model_id)
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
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
                lora_alpha=lora_alpha,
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
                        f"[train_unsloth] WARNING: 4-bit quantization unavailable in PEFT fallback on CUDA "
                        f"({type(bnb_exc).__name__}: {bnb_exc}); loading without 4-bit quantization.",
                        file=sys.stderr,
                        flush=True,
                    )
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
            is_4bit = bool(getattr(base, "is_loaded_in_4bit", False))
            is_8bit = bool(getattr(base, "is_loaded_in_8bit", False))
            is_kbit = is_4bit or is_8bit
            if self.device == "cuda" and not is_4bit:
                print(
                    "[train_unsloth] WARNING: PEFT fallback on CUDA is running WITHOUT 4-bit quantization "
                    f"(is_loaded_in_8bit={is_8bit}, dtype={fallback_dtype}); "
                    "VRAM consumption will be substantially higher.",
                    file=sys.stderr,
                    flush=True,
                )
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
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.model = get_peft_model(base, peft_cfg)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self._validate_max_seq_len(max_seq_len)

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
            from safetensors import safe_open
            from safetensors.torch import load_file
            with safe_open(str(self._pending_ckpt), framework="pt", device="cpu") as sf:
                pending_meta = sf.metadata() or {}
            self._validate_ckpt_provenance(pending_meta, self._pending_ckpt)
            state = load_file(str(self._pending_ckpt))
            self._validate_lora_load(state, self._pending_ckpt)
            opt_path = Path(f"{self._pending_ckpt}.opt.pt")
            if opt_path.exists():
                self._apply_opt_state(opt_path)
                _safe_unlink(opt_path, allowed_dir=self._pending_ckpt.parent)
            else:
                msg = (
                    f"Resume checkpoint {self._pending_ckpt} is missing optimizer sidecar {opt_path}; "
                    "resuming with fresh optimizer state."
                )
                if self.strict_resume:
                    raise RuntimeError(f"strict_resume=True: {msg}")
                print(f"[train_unsloth] WARNING: {msg}", file=sys.stderr, flush=True)
            _safe_unlink(self._pending_ckpt, allowed_dir=self._pending_ckpt.parent)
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

    def _tokenize_with_eos(self, texts: list[str], max_seq_len: int) -> Any:
        enc = self.tokenizer(
            [self._append_eos(t) for t in texts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        )
        raw_eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(raw_eos_id, (list, tuple)) and raw_eos_id:
            raw_eos_id = raw_eos_id[0]
        if isinstance(raw_eos_id, int) and not isinstance(raw_eos_id, bool):
            input_ids = enc["input_ids"]
            if input_ids.ndim == 2 and input_ids.shape[1] > 0:
                attn = enc.get("attention_mask")
                for row_idx in range(input_ids.shape[0]):
                    if attn is not None:
                        non_pad = attn[row_idx].nonzero(as_tuple=False)
                        if non_pad.numel() == 0:
                            continue
                        last_idx = int(non_pad[-1].item())
                    else:
                        last_idx = input_ids.shape[1] - 1
                    if int(input_ids[row_idx, last_idx].item()) != raw_eos_id:
                        input_ids[row_idx, last_idx] = raw_eos_id
        return enc

    def train_step(self, config: dict[str, Any], step: int, batch_indices: list[int]) -> tuple[float, float]:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            return 1.0 / (step + 1), 0.5

        import torch

        self._setup(config)
        self.model.train()
        max_seq_len = self._validate_max_seq_len(_parse_int_cfg(config, "seq_len", 1024, min_val=2))
        micro_bs = _parse_int_cfg(config, "micro_batch_size", 1, min_val=1)
        oom_exc_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)

        # Pre-tokenize micro-batches on CPU to compute exact valid shifted token weights.
        micro_batches: list[tuple[Any, Any, int]] = []
        total_valid_tokens = 0
        for start in range(0, len(batch_indices), micro_bs):
            chunk_idx = batch_indices[start : start + micro_bs]
            texts = [str(self.dataset[i % len(self.dataset)]["text"]) for i in chunk_idx]
            enc_cpu = self._tokenize_with_eos(texts, max_seq_len)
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
                    if self._should_use_autocast():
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
                    loss_val = float(loss.detach().cpu())
                    if not math.isfinite(loss_val):
                        print(
                            f"[train_unsloth] ERROR: Non-finite forward loss ({loss_val}) at step {step}; "
                            "failing cleanly without GradScaler retry.",
                            file=sys.stderr,
                            flush=True,
                        )
                        self.optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError(f"Non-finite forward loss at step {step}: loss={loss_val}")
                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    total_loss += loss_val
                except Exception as exc:
                    if oom_exc_type is not None and isinstance(exc, oom_exc_type):
                        oom_msg = (
                            f"CUDA out of memory at step {step} "
                            f"(seq_len={max_seq_len}, micro_bs={micro_bs}): {exc}"
                        )
                        del out, loss, enc, labels
                        self.optimizer.zero_grad(set_to_none=True)
                        gc.collect()
                        if hasattr(torch, "cuda") and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise oom_exc_type(oom_msg) from None
                    raise
                finally:
                    out = None
                    loss = None
                    enc = None
                    labels = None

            if not math.isfinite(total_loss):
                print(
                    f"[train_unsloth] ERROR: Non-finite forward loss ({total_loss}) at step {step}; "
                    "failing cleanly without GradScaler retry.",
                    file=sys.stderr,
                    flush=True,
                )
                self.optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite forward loss at step {step}: loss={total_loss}")

            scaler_active = bool(self.scaler is not None and self.scaler.is_enabled())
            if scaler_active:
                self.scaler.unscale_(self.optimizer)

            gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
            if scaler_active and self.use_fp16_scaler and not math.isfinite(gnorm):
                self._scaler_overflows += 1
                self.optimizer.zero_grad(set_to_none=True)
                new_scale = max(2.0 ** -10, self.scaler.get_scale() * self.scaler.get_backoff_factor())
                self.scaler.update(new_scale=new_scale)
                growth_tracker = getattr(self.scaler, "_growth_tracker", None)
                if growth_tracker is not None and hasattr(growth_tracker, "fill_"):
                    growth_tracker.fill_(0)
                if self._scaler_overflows <= max_scaler_overflows:
                    continue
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

        full_sd = self.model.state_dict()
        trainable_names: set[str] = set()
        if hasattr(self.model, "named_parameters"):
            trainable_names = {
                n for n, param in self.model.named_parameters() if getattr(param, "requires_grad", False)
            }
        ckpt_state = {
            k: v.detach().cpu().contiguous()
            for k, v in full_sd.items()
            if "lora_" in k or k in trainable_names
        }
        if not ckpt_state:
            raise RuntimeError("No trainable or lora_ parameters found; refusing to save empty checkpoint")

        meta = {
            "step": str(step),
            "dataset_len": str(len(self.dataset)),
            "dataset_sha256": str(self.dataset_sha256 or ""),
            "model_id": str(self.model_id or ""),
            "lora_r": str(self.lora_r) if self.lora_r is not None else "",
            "lora_alpha": str(self.lora_alpha) if self.lora_alpha is not None else "",
        }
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
            save_file(ckpt_state, str(tmp_local), metadata=meta)
            # Replace model weights BEFORE optimizer state so .opt.pt never outruns .safetensors on crash.
            os.replace(tmp_local, local_path)
            tmp_local = None
            if tmp_opt is not None:
                os.replace(tmp_opt, opt_path)
                tmp_opt = None
        except BaseException:
            if tmp_opt is not None:
                _safe_unlink(tmp_opt, allowed_dir=local_path.parent)
            if tmp_local is not None:
                _safe_unlink(tmp_local, allowed_dir=local_path.parent)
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
                # Never unlink shared HF cache symlinks; retry with force_download=True instead.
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
            raise RuntimeError(f"Failed to read safetensors metadata for {uri}: {meta_exc}") from meta_exc

        self._validate_ckpt_provenance(meta, uri)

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
        else:
            msg = (
                f"Resume checkpoint {uri} has no opt_sha256 metadata (.opt.pt sidecar missing); "
                "optimizer state will not be restored."
            )
            if self.strict_resume:
                raise RuntimeError(f"strict_resume=True: {msg}")
            print(f"[train_unsloth] WARNING: {msg}", file=sys.stderr, flush=True)

        if self.initialized:
            state = load_file(str(downloaded))
            self._validate_lora_load(state, downloaded)
            if opt_downloaded is not None and opt_downloaded.exists() and self.optimizer is not None:
                self._apply_opt_state(opt_downloaded)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            resume_copy = dst.parent / f"{dst.name}.pending.safetensors"
            pending_opt = Path(f"{resume_copy}.opt.pt")
            _safe_unlink(pending_opt, allowed_dir=dst.parent)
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
        max_seq_len = self._validate_max_seq_len(_parse_int_cfg(config, "seq_len", 1024, min_val=2))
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
                    enc = self._tokenize_with_eos([str(r["text"])], max_seq_len).to(self.device)
                    labels = enc["input_ids"].clone()
                    if "attention_mask" in enc:
                        labels[enc["attention_mask"] == 0] = -100
                    valid_tokens = int((labels[:, 1:] != -100).sum().item()) if labels.shape[1] >= 2 else 0
                    if valid_tokens <= 0:
                        continue
                    enc["labels"] = labels
                    if self._should_use_autocast():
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

    def maybe_export_merged(self, config: dict[str, Any] | None = None) -> Path | None:
        cfg = config if config is not None else self._last_config
        if self.is_smoke or not self.initialized or not cfg.get("export_merged"):
            return None
        export_format = str(cfg.get("export_format", "hf"))
        out_dir = cfg.get("export_output_dir") or (
            Path(os.environ.get("CKPT_TMP_DIR", tempfile.gettempdir())) / "merged_export"
        )
        return export_merged_model(self.model, self.tokenizer, out_dir, export_format=export_format)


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
        "engine": "qlora",
    }
    sig_params = inspect.signature(run_resilient_job).parameters
    if "dataset_sha256_fn" in sig_params:
        run_kwargs["dataset_sha256_fn"] = lambda: trainer.dataset_sha256
    run_resilient_job(**run_kwargs)
    exported_dir = trainer.maybe_export_merged()
    if exported_dir is not None:
        print(f"[train_unsloth] Exported merged model to {exported_dir}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "local_4060"
    run_qlora_worker(backend=be)
