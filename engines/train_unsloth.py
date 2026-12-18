# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any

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
        self.device = "cuda"
        self._pending_ckpt: Path | None = None

    def prepare(self, config: dict[str, Any]) -> int:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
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
        else:
            self.optimizer.load_state_dict(state_blob)

    def _setup(self, config: dict[str, Any]) -> None:
        if self.initialized:
            return
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.initialized = True
            return

        import torch

        if "seed" in config and config["seed"] is not None:
            seed_val = int(config["seed"])
            random.seed(seed_val)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model_id = config.get("model_id", "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
        max_seq_len = max(1, int(config.get("seq_len", 1024)))
        lora_r = int(config.get("lora_r", 16))
        lr = float(config.get("lr", 2e-4))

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
                random_state=int(config.get("seed", 42)),
            )
        except (ImportError, OSError, RuntimeError) as exc:
            print(
                f"[train_unsloth] Unsloth unavailable ({type(exc).__name__}: {exc}); falling back to PEFT.",
                file=sys.stderr,
                flush=True,
            )
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.using_peft_fallback = True
            try:
                from liger_kernel.transformers import apply_liger_kernel_to_qwen2
                low_mid = model_id.lower()
                if "qwen2" in low_mid and "vl" not in low_mid and "qwen3" not in low_mid:
                    apply_liger_kernel_to_qwen2()
            except Exception:
                pass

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
                except Exception:
                    pass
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
            weight_decay=float(config.get("weight_decay", 0.01)),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler) if self.device == "cuda" else None

        if not self.dataset:
            self._load_dataset(config)
        if self._pending_ckpt is not None and self._pending_ckpt.exists():
            from safetensors.torch import load_file
            state = load_file(str(self._pending_ckpt))
            ckpt_lora_keys = {k for k in state if "lora_" in k}
            result = self.model.load_state_dict(state, strict=False)
            missing_lora = [k for k in getattr(result, "missing_keys", ()) if "lora_" in k]
            unexpected_lora = [k for k in getattr(result, "unexpected_keys", ()) if "lora_" in k]
            matched_lora = ckpt_lora_keys - set(unexpected_lora)
            if not matched_lora:
                raise RuntimeError(
                    f"Resume checkpoint {self._pending_ckpt} matched zero lora_ keys "
                    f"(missing={len(missing_lora)}, unexpected={len(unexpected_lora)})"
                )
            if missing_lora or unexpected_lora:
                print(
                    f"[train_unsloth] Resume load_state_dict warning for {self._pending_ckpt}: "
                    f"missing_lora={missing_lora}, unexpected_lora={unexpected_lora}",
                    file=sys.stderr,
                    flush=True,
                )
            opt_path = Path(f"{self._pending_ckpt}.opt.pt")
            if opt_path.exists():
                self._apply_opt_state(opt_path)
                opt_path.unlink(missing_ok=True)
            self._pending_ckpt.unlink(missing_ok=True)
            self._pending_ckpt = None
        self.initialized = True

    def _resolve_dataset_path(self, path_or_uri: str) -> Path:
        if path_or_uri.startswith("hf://"):
            if HfFileSystem is None or hf_hub_download is None:
                raise RuntimeError("huggingface_hub is required to resolve hf:// dataset paths")
            tok = os.environ.get("HF_TOKEN") or None
            resolved = HfFileSystem(token=tok).resolve_path(path_or_uri)
            return Path(
                hf_hub_download(
                    repo_id=resolved.repo_id,
                    filename=resolved.path_in_repo,
                    repo_type=resolved.repo_type,
                    revision=resolved.revision,
                    token=tok,
                )
            )
        return Path(path_or_uri)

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
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not rows:
                    raise ValueError(f"dataset_path is empty: {ds_path}")
                self.dataset = rows
                return
        elif not (self.is_smoke or config.get("allow_dummy")):
            raise ValueError("dataset_path is required unless smoke mode or allow_dummy is enabled")

        self.dataset = [
            {"text": f"Question: Solve x + {i} = {i * 2}. Answer: x = {i}."} for i in range(1, 1001)
        ]

    def train_step(self, config: dict[str, Any], step: int, batch_indices: list[int]) -> tuple[float, float]:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            return 1.0 / (step + 1), 0.5

        import torch

        self._setup(config)
        self.model.train()
        max_seq_len = max(1, int(config.get("seq_len", 1024)))
        micro_bs = max(1, int(config.get("micro_batch_size", 1)))
        oom_exc_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        total_items = max(1, len(batch_indices))

        stepped = False
        for _ov_attempt in range(5):
            self.optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0

            for start in range(0, len(batch_indices), micro_bs):
                chunk_idx = batch_indices[start : start + micro_bs]
                weight = len(chunk_idx) / total_items
                texts = [self.dataset[i % len(self.dataset)]["text"] for i in chunk_idx]
                enc = self.tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                ).to(self.device)
                labels = enc["input_ids"].clone()
                if "attention_mask" in enc:
                    labels[enc["attention_mask"] == 0] = -100
                enc["labels"] = labels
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
                except Exception as exc:
                    if oom_exc_type is not None and isinstance(exc, oom_exc_type):
                        self.optimizer.zero_grad(set_to_none=True)
                        if hasattr(torch, "cuda") and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise oom_exc_type(
                            f"CUDA out of memory at step {step} "
                            f"(seq_len={max_seq_len}, micro_bs={micro_bs}): {exc}"
                        ) from exc
                    raise
                total_loss += float(loss.detach().cpu())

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
                self.scaler.update(
                    new_scale=max(1.0, self.scaler.get_scale() * self.scaler.get_backoff_factor())
                )
                if not math.isfinite(total_loss) and _ov_attempt >= 2:
                    raise RuntimeError(
                        f"Non-finite forward loss persisted after GradScaler retries at step {step}: loss={total_loss}"
                    )
                if self._scaler_overflows <= 20 and _ov_attempt < 4:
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

    def load_ckpt(self, uri: str, expected_sha: str, dst: Path) -> None:
        if self.is_smoke:
            return

        repo_id = _require_env("HF_CKPT_REPO")
        hf_token = _require_env("HF_TOKEN")
        prefix = f"hf://{repo_id}/"
        if not uri.startswith(prefix):
            raise RuntimeError(f"Unsupported checkpoint URI for {repo_id}: {uri}")
        rel = uri[len(prefix):]
        from pathlib import PurePosixPath
        if not rel or rel.startswith("/") or ".." in PurePosixPath(rel).parts:
            raise RuntimeError(f"Invalid checkpoint relative path: {rel!r}")
        if hf_hub_download is None:
            raise RuntimeError("huggingface_hub is required to download checkpoints")
        from safetensors import safe_open
        from safetensors.torch import load_file

        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=hf_token))
        if sha256_file(downloaded) != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on {uri}")

        try:
            with safe_open(str(downloaded), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                expected_opt_sha = meta.get("opt_sha256", "")
        except Exception as meta_exc:
            raise RuntimeError(f"Failed to read safetensors metadata for {uri}: {meta_exc}") from meta_exc

        opt_downloaded: Path | None = None
        if expected_opt_sha:
            try:
                opt_downloaded = Path(hf_hub_download(repo_id=repo_id, filename=f"{rel}.opt.pt", repo_type="model", token=hf_token))
                if sha256_file(opt_downloaded) != expected_opt_sha:
                    raise RuntimeError(f"SHA-256 mismatch on {uri}.opt.pt")
            except RuntimeError:
                raise
            except Exception as opt_exc:
                raise RuntimeError(f"Missing required opt sidecar {uri}.opt.pt: {opt_exc}") from opt_exc
            if not opt_downloaded.exists():
                raise RuntimeError(f"Missing required opt sidecar {uri}.opt.pt")

        if self.initialized:
            state = load_file(str(downloaded))
            ckpt_lora_keys = {k for k in state if "lora_" in k}
            result = self.model.load_state_dict(state, strict=False)
            missing_lora = [k for k in getattr(result, "missing_keys", ()) if "lora_" in k]
            unexpected_lora = [k for k in getattr(result, "unexpected_keys", ()) if "lora_" in k]
            matched_lora = ckpt_lora_keys - set(unexpected_lora)
            if not matched_lora:
                raise RuntimeError(
                    f"Resume checkpoint {downloaded} matched zero lora_ keys "
                    f"(missing={len(missing_lora)}, unexpected={len(unexpected_lora)})"
                )
            if missing_lora or unexpected_lora:
                print(
                    f"[train_unsloth] Resume load_state_dict warning for {downloaded}: "
                    f"missing_lora={missing_lora}, unexpected_lora={unexpected_lora}",
                    file=sys.stderr,
                    flush=True,
                )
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
        if self.is_smoke or not self.initialized:
            return None
        val_path = config.get("val_dataset_path")
        if not val_path:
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

        rows = [json.loads(ln) for ln in resolved_val.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            return None
        max_seq_len = max(1, int(config.get("seq_len", 1024)))
        self.model.eval()
        losses: list[float] = []
        skipped_none = 0
        skipped_nonfinite = 0
        try:
            amp_dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            with torch.inference_mode():
                for r in rows[:64]:
                    enc = self.tokenizer(
                        [r["text"]],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq_len,
                    ).to(self.device)
                    labels = enc["input_ids"].clone()
                    if "attention_mask" in enc:
                        labels[enc["attention_mask"] == 0] = -100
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
        if not losses:
            return None
        mean_loss = sum(losses) / len(losses)
        if not math.isfinite(mean_loss):
            return None
        clamped_loss = max(0.0, min(mean_loss, 20.0))
        return round(math.exp(-clamped_loss), 4)


def run_qlora_worker(backend: str = "local_4060", max_wall_seconds: int = 34200, job_id: str | None = None) -> None:
    if HfApi is None or CommitOperationAdd is None:
        raise RuntimeError("huggingface_hub is required to run QLoRA worker uploads")
    trainer = UnslothQLoRATrainer()
    api = HfApi(token=_require_env("HF_TOKEN"))
    repo_id = _require_env("HF_CKPT_REPO")

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        opt_path = Path(f"{local_path}.opt.pt")
        if opt_path.exists():
            api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"ckpt {remote_key}",
                operations=[
                    CommitOperationAdd(path_in_repo=f"ckpts/{remote_key}", path_or_fileobj=str(local_path)),
                    CommitOperationAdd(path_in_repo=f"ckpts/{remote_key}.opt.pt", path_or_fileobj=str(opt_path)),
                ],
            )
        else:
            from safetensors import safe_open
            with safe_open(str(local_path), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
            if meta.get("opt_sha256"):
                raise FileNotFoundError(
                    f"Missing required optimizer sidecar {opt_path} (expected opt_sha256={meta['opt_sha256']})"
                )
            api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    run_resilient_job(
        backend=backend,
        worker_instance_id=f"{backend}-{socket.gethostname()}-{os.getpid()}",
        train_step_fn=trainer.train_step,
        save_ckpt_fn=trainer.save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=trainer.load_ckpt,
        init_fn=trainer.prepare,
        eval_fn=trainer.eval_val,
        job_id=job_id,
        max_wall_seconds=max_wall_seconds,
    )


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "local_4060"
    run_qlora_worker(backend=be)
