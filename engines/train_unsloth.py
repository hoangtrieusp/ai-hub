from __future__ import annotations

import json
import os
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from huggingface_hub import HfApi, hf_hub_download
from worker_wrapper import run_resilient_job, sha256_file


class UnslothQLoRATrainer:

    def __init__(self) -> None:
        self.initialized = False
        self.is_smoke = False
        self.using_peft_fallback = False
        self.model: Any = None
        self.tokenizer: Any = None
        self.optimizer: Any = None
        self.dataset: list[dict[str, str]] = []
        self.device = "cuda"
        self._pending_ckpt: Path | None = None

    def prepare(self, config: dict[str, Any]) -> int:
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            return 100
        self._load_dataset(config)
        return len(self.dataset)

    def _setup(self, config: dict[str, Any]) -> None:
        if self.initialized:
            return
        if config.get("model_id") == "smoke-test":
            self.is_smoke = True
            self.initialized = True
            return

        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = config.get("model_id", "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
        max_seq_len = int(config.get("seq_len", 1024))
        lora_r = int(config.get("lora_r", 16))
        lr = float(config.get("lr", 2e-4))

        mup_mult = 1.0 if config.get("mup_lr_prescaled") else float(config.get("mup_width_mult", 1.0))
        effective_lr = lr / max(mup_mult, 1e-6)

        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen2
            if "qwen" in model_id.lower():
                apply_liger_kernel_to_qwen2()
        except Exception:
            pass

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
        except ImportError:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.using_peft_fallback = True
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            use_bf16 = self.device == "cuda" and torch.cuda.is_bf16_supported()
            fallback_dtype = (torch.bfloat16 if use_bf16 else torch.float16) if self.device == "cuda" else torch.float32
            base = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=fallback_dtype,
            )
            base.to(self.device)
            peft_cfg = LoraConfig(r=lora_r, lora_alpha=lora_r * 2, target_modules=["q_proj", "v_proj"])
            self.model = get_peft_model(base, peft_cfg)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=effective_lr,
            weight_decay=float(config.get("weight_decay", 0.01)),
        )
        if not self.dataset:
            self._load_dataset(config)
        if self._pending_ckpt is not None and self._pending_ckpt.exists():
            from safetensors.torch import load_file
            self.model.load_state_dict(load_file(str(self._pending_ckpt)), strict=False)
            opt_path = self._pending_ckpt.with_suffix(".opt.pt")
            if opt_path.exists():
                self.optimizer.load_state_dict(torch.load(str(opt_path), map_location=self.device))
                opt_path.unlink(missing_ok=True)
            self._pending_ckpt.unlink(missing_ok=True)
            self._pending_ckpt = None
        self.initialized = True

    def _load_dataset(self, config: dict[str, Any]) -> None:
        ds_path = config.get("dataset_path")
        if ds_path:
            p = Path(ds_path)
            if not p.exists():
                if not config.get("allow_dummy"):
                    raise FileNotFoundError(f"dataset_path not found: {ds_path}")
            else:
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not rows:
                    raise ValueError(f"dataset_path is empty: {ds_path}")
                self.dataset = rows
                return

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
        max_seq_len = int(config.get("seq_len", 1024))
        micro_bs = max(1, int(config.get("micro_batch_size", 1)))
        grad_accum = max(1, (len(batch_indices) + micro_bs - 1) // micro_bs)

        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for start in range(0, len(batch_indices), micro_bs):
            chunk_idx = batch_indices[start : start + micro_bs]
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
            if self.using_peft_fallback and self.device == "cuda":
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = self.model(**enc)
                    loss = out.loss / grad_accum
            else:
                out = self.model(**enc)
                loss = out.loss / grad_accum
            loss.backward()
            total_loss += float(loss.detach().cpu())

        gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
        self.optimizer.step()
        return total_loss, gnorm

    def save_ckpt(self, local_path: Path, step: int) -> None:
        if self.is_smoke or not self.initialized:
            local_path.write_bytes(f"smoke-step-{step}".encode("utf-8"))
            return
        import torch
        from safetensors.torch import save_file

        lora_state = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items() if "lora_" in k}
        meta = {"step": str(step), "dataset_len": str(len(self.dataset))}
        save_file(lora_state, str(local_path), metadata=meta)
        if self.optimizer is not None:
            torch.save(self.optimizer.state_dict(), str(local_path.with_suffix(".opt.pt")))

    def load_ckpt(self, uri: str, expected_sha: str, dst: Path) -> None:
        if self.is_smoke:
            return
        import torch
        from safetensors.torch import load_file

        repo_id = os.environ["HF_CKPT_REPO"]
        rel = uri.split(f"hf://{repo_id}/", 1)[1]
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=os.environ["HF_TOKEN"]))
        if sha256_file(downloaded) != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on {uri}")
        opt_downloaded: Path | None = None
        try:
            opt_downloaded = Path(hf_hub_download(repo_id=repo_id, filename=f"{rel}.opt.pt", repo_type="model", token=os.environ["HF_TOKEN"]))
        except Exception:
            opt_downloaded = None
        if self.initialized:
            state = load_file(str(downloaded))
            self.model.load_state_dict(state, strict=False)
            if opt_downloaded is not None and opt_downloaded.exists() and self.optimizer is not None:
                self.optimizer.load_state_dict(torch.load(str(opt_downloaded), map_location=self.device))
        else:
            resume_copy = dst.with_suffix(".pending.safetensors")
            shutil.copyfile(downloaded, resume_copy)
            if opt_downloaded is not None and opt_downloaded.exists():
                shutil.copyfile(opt_downloaded, resume_copy.with_suffix(".opt.pt"))
            self._pending_ckpt = resume_copy

    def eval_val(self, config: dict[str, Any]) -> float | None:
        if self.is_smoke or not self.initialized:
            return None
        val_path = config.get("val_dataset_path")
        if not val_path or not Path(val_path).exists():
            return None
        import math
        import torch

        rows = [json.loads(ln) for ln in Path(val_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows:
            return None
        max_seq_len = int(config.get("seq_len", 1024))
        self.model.eval()
        losses: list[float] = []
        try:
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
                    out = self.model(**enc)
                    losses.append(float(out.loss.detach().cpu()))
        finally:
            self.model.train()
        if not losses:
            return None
        mean_loss = sum(losses) / len(losses)
        return round(math.exp(-min(mean_loss, 20.0)), 4)


def run_qlora_worker(backend: str = "local_4060", max_wall_seconds: int = 34200) -> None:
    trainer = UnslothQLoRATrainer()
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        opt_path = local_path.with_suffix(".opt.pt")
        if opt_path.exists():
            api.upload_file(path_or_fileobj=str(opt_path), path_in_repo=f"ckpts/{remote_key}.opt.pt", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    run_resilient_job(
        backend=backend,
        worker_instance_id=f"{backend}-{socket.gethostname()}",
        train_step_fn=trainer.train_step,
        save_ckpt_fn=trainer.save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=trainer.load_ckpt,
        init_fn=trainer.prepare,
        eval_fn=trainer.eval_val,
        max_wall_seconds=max_wall_seconds,
    )


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "local_4060"
    run_qlora_worker(backend=be)
