# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

REQUIRED_PKGS = {
    "bitsandbytes": "bitsandbytes>=0.43.0",
    "peft": "peft",
    "trl": "trl",
    "accelerate": "accelerate",
}
def _needs_install(mod: str) -> bool:
    if importlib.util.find_spec(mod) is None:
        return True
    if mod == "bitsandbytes":
        try:
            ver = tuple(int(x) for x in importlib.metadata.version("bitsandbytes").split(".")[:2])
            return ver < (0, 43)
        except Exception:
            return True
    return False


missing = [spec for mod, spec in REQUIRED_PKGS.items() if _needs_install(mod)]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *missing])

from kaggle_secrets import UserSecretsClient

secrets = UserSecretsClient()
for key in ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO"):
    if not os.environ.get(key):
        try:
            os.environ[key] = secrets.get_secret(key)
        except Exception as exc:
            raise RuntimeError(f"Missing required Kaggle secret: {key}") from exc

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engines.train_unsloth import run_qlora_worker


if __name__ == "__main__":
    run_qlora_worker(backend="kaggle_t4", max_wall_seconds=41400)
