# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_REQUIRED_ENV_KEYS = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")
_missing_env_keys = [k for k in _REQUIRED_ENV_KEYS if not (os.environ.get(k) or "").strip()]
if _missing_env_keys:
    from kaggle_secrets import UserSecretsClient

    secrets = UserSecretsClient()
    for key in _missing_env_keys:
        try:
            val = (secrets.get_secret(key) or "").strip()
        except Exception as exc:
            raise RuntimeError(f"Missing required Kaggle secret: {key}") from exc
        if not val:
            raise RuntimeError(f"Missing required Kaggle secret (empty value): {key}")
        os.environ[key] = val
for key in _REQUIRED_ENV_KEYS:
    os.environ[key] = os.environ[key].strip()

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
            m = re.match(r"^(\d+)\.(\d+)", importlib.metadata.version("bitsandbytes"))
            if not m:
                return True
            return (int(m.group(1)), int(m.group(2))) < (0, 43)
        except Exception:
            return True
    return False


missing = [spec for mod, spec in REQUIRED_PKGS.items() if _needs_install(mod)]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *missing], timeout=300)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
os.environ.setdefault("ZERO_STEP_TIMEOUT_SEC", "600")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

hf_home = Path(os.environ["HF_HOME"])
probe_path = hf_home
while not probe_path.exists() and probe_path != probe_path.parent:
    probe_path = probe_path.parent
try:
    free_gb = shutil.disk_usage(probe_path).free / (1024 ** 3)
    if free_gb < 10.0:
        print(f"[AI-HUB] WARNING: Low free disk space on HF_HOME ({hf_home}): {free_gb:.1f} GB (< 10 GB)", flush=True)
except OSError as exc:
    print(f"[AI-HUB] WARNING: Could not check disk space for HF_HOME ({hf_home}): {exc}", flush=True)

from engines.train_unsloth import run_qlora_worker
from worker_wrapper import parse_wall_seconds, validate_worker_env


if __name__ == "__main__":
    validate_worker_env()
    run_qlora_worker(backend="kaggle_t4", max_wall_seconds=parse_wall_seconds(41400))
