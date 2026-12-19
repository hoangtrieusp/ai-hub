# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU DDP launcher for Kaggle T4x2.

Auto-detects available CUDA devices; launches `torchrun --nproc_per_node=<N>`
when 2+ GPUs are visible and falls back cleanly to single-process execution
on 1 GPU (or CPU smoke runs).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def detect_gpu_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


def build_launch_cmd(target_script: str | Path, gpu_count: int) -> list[str]:
    script = str(Path(target_script))
    if gpu_count >= 2:
        torchrun_bin = shutil.which("torchrun")
        if torchrun_bin:
            return [torchrun_bin, "--standalone", f"--nproc_per_node={gpu_count}", script]
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpu_count}", script]
    return [sys.executable, script]


def main() -> int:
    target = Path(__file__).resolve().parent / "run.py"
    gpus = detect_gpu_count()
    env = dict(os.environ)
    if gpus >= 2:
        env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(gpus)))
    cmd = build_launch_cmd(target, gpus)
    print(f"[KAGGLE-DDP] Launching ({gpus} GPUs): {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
