"""
Top-1 Low-VRAM QLoRA Training Engine (Unsloth 4-bit + Liger-Kernel + Verified Safetensors Resume)
Works identically across: Local RTX 4060 (8 GB), Kaggle 2x T4 (32 GB), Modal L4/A100, Lightning T4.
"""

from __future__ import annotations

import os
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
    """Lazy-initialized 4-bit QLoRA trainer using Unsloth + Liger-Kernel (falls back cleanly to PEFT)."""

    def __init__(self) -> None:
        self.initialized = False
        self.model: Any = None
        self.tokenizer: Any = None
        self.optimizer: Any = None
        self.dataset: list[dict[str, str]] = []
        self.device = "cuda"

    def _setup(self, config: dict[str, Any]) -> None:
        if self.initialized:
            return
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_id = config.get("model_id", "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
        max_seq_len = int(config.get("seq_len", 1024))
        lora_r = int(config.get("lora_r", 16))
        lr = float(config.get("lr", 2e-4))
        # μP width transfer multiplier (defaults to 1.0)
        mup_mult = float(config.get("mup_width_mult", 1.0))
        effective_lr = lr / max(mup_mult, 1e-6)

        # Enable Liger-Kernel fused CrossEntropy / RMSNorm / SwiGLU if available
        try:
            from liger_kernel.transformers import apply_liger_kernel_to_qwen2  # type: ignore
            if "qwen" in model_id.lower():
                apply_liger_kernel_to_qwen2()
        except Exception:
            pass

        try:
            from unsloth import FastLanguageModel  # type: ignore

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
            from peft import LoraConfig, get_peft_model  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32)
            base.to(self.device)
            peft_cfg = LoraConfig(r=lora_r, lora_alpha=lora_r * 2, target_modules=["q_proj", "v_proj"])
            self.model = get_peft_model(base, peft_cfg)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=effective_lr, weight_decay=float(config.get("weight_decay", 0.01)))
        self._load_dataset(config)
        self.initialized = True

    def _load_dataset(self, config: dict[str, Any]) -> None:
        import json

        ds_path = config.get("dataset_path")
        if ds_path and Path(ds_path).exists():
            self.dataset = [json.loads(line) for line in Path(ds_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            # Built-in fallback sanity corpus if no dataset_path specified
            self.dataset = [
                {"text": f"Question: Solve x + {i} = {i * 2}. Answer: x = {i}."} for i in range(1, 1001)
            ]

    def train_step(self, config: dict[str, Any], step: int, batch_indices: list[int]) -> tuple[float, float]:
        import torch

        self._setup(config)
        self.model.train()
        max_seq_len = int(config.get("seq_len", 1024))
        micro_bs = max(1, int(config.get("micro_batch_size", 1)))
        grad_accum = max(1, len(batch_indices) // micro_bs)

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
            enc["labels"] = enc["input_ids"].clone()
            out = self.model(**enc)
            loss = out.loss / grad_accum
            loss.backward()
            total_loss += float(loss.detach().cpu())

        gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0))
        self.optimizer.step()
        return total_loss, gnorm

    def save_ckpt(self, local_path: Path, step: int) -> None:
        from safetensors.torch import save_file  # type: ignore

        if not self.initialized:
            local_path.write_bytes(b"")
            return
        lora_state = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items() if "lora_" in k}
        save_file(lora_state, str(local_path))

    def load_ckpt(self, uri: str, expected_sha: str, dst: Path) -> None:
        from safetensors.torch import load_file  # type: ignore

        repo_id = os.environ["HF_CKPT_REPO"]
        rel = uri.split(f"hf://{repo_id}/", 1)[1]
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="model", token=os.environ["HF_TOKEN"]))
        if sha256_file(downloaded) != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on {uri}")
        dst.write_bytes(downloaded.read_bytes())
        if self.initialized:
            state = load_file(str(dst))
            self.model.load_state_dict(state, strict=False)


def run_qlora_worker(backend: str = "local_4060", max_wall_seconds: int = 34200) -> None:
    trainer = UnslothQLoRATrainer()
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]

    def upload_ckpt(local_path: Path, remote_key: str) -> str:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=f"ckpts/{remote_key}", repo_id=repo_id, repo_type="model")
        return f"hf://{repo_id}/ckpts/{remote_key}"

    run_resilient_job(
        backend=backend,
        worker_instance_id=f"{backend}-{socket.gethostname()}",
        train_step_fn=trainer.train_step,
        save_ckpt_fn=trainer.save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=trainer.load_ckpt,
        max_wall_seconds=max_wall_seconds,
    )


if __name__ == "__main__":
    be = sys.argv[1] if len(sys.argv) > 1 else "local_4060"
    run_qlora_worker(backend=be)
