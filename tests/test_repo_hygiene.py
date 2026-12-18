# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_legal_and_governance_files_exist():
    for fname in ("LICENSE", "NOTICE", "CITATION.cff", "SECURITY.md", "CODE_OF_CONDUCT.md"):
        assert (REPO_ROOT / fname).is_file(), f"Missing {fname}"
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0" in lic


def test_spdx_license_header_script_passes():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_license_headers.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == 0, f"Header check failed:\n{res.stdout}\n{res.stderr}"


def test_env_example_no_live_secrets_and_has_required_keys():
    env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", env_text)
    assert not re.search(r"gsk_[A-Za-z0-9]{20,}", env_text)
    assert not re.search(r"sk-or-v1-[A-Za-z0-9]{20,}", env_text)
    for key in ("AI_HUB_URL", "AI_HUB_ADMIN_TOKEN", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO", "LOCAL_MIN_VRAM_GB", "KAGGLE_T4_SLUG", "KAGGLE_TPU_SLUG", "LOCAL_OPENAI_URL", "MAX_WALL_SECONDS"):
        assert f"{key}=" in env_text, f"Missing {key} in .env.example"


def test_gitignore_protects_secrets():
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".env", "!.env.example", ".dev.vars", "kaggle.json", "*.pem", "*.key"):
        assert pattern in gi, f"Missing {pattern} in .gitignore"


def test_no_leaked_personal_kaggle_slugs():
    for rel in ("README.md", "CONTRIBUTING.md", ".env.example", "dispatch.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "tyonesp/" not in txt, f"Personal slug leaked in {rel}"
