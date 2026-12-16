import os
import sys
from pathlib import Path

from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for key in ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO"):
    os.environ.setdefault(key, secrets.get_secret(key))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    run_qlora_worker(backend="kaggle_t4", max_wall_seconds=41400)
