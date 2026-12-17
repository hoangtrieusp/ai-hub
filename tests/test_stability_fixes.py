# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestVisionWorkerStability(unittest.TestCase):
    def test_sanitize_child_env_strips_and_blocks(self) -> None:
        from engines.vision_worker import _sanitize_child_env

        base = {
            "PATH": "/usr/bin",
            "AI_HUB_ADMIN_TOKEN": "secret-admin",
            "AI_HUB_WORKER_TOKEN": "secret-worker",
            "HF_TOKEN": "hf-real",
            "KEEP_ME": "1",
        }
        overrides = {
            "LD_PRELOAD": "/tmp/evil.so",
            "PATH": "/tmp/evil",
            "HF_TOKEN": "hf-override",
            "CUSTOM_VAR": "ok",
        }
        env = _sanitize_child_env(base, overrides)
        self.assertNotIn("AI_HUB_ADMIN_TOKEN", env)
        self.assertNotIn("AI_HUB_WORKER_TOKEN", env)
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["HF_TOKEN"], "hf-real")
        self.assertNotIn("LD_PRELOAD", env)
        self.assertEqual(env["CUSTOM_VAR"], "ok")
        self.assertEqual(env["KEEP_ME"], "1")

    def test_parse_step_from_line(self) -> None:
        from engines.vision_worker import _parse_step_from_line

        self.assertEqual(_parse_step_from_line("train step=12 loss=0.4"), 12)
        self.assertEqual(_parse_step_from_line("STEP: 500/9000"), 500)
        self.assertIsNone(_parse_step_from_line("downloading file.zip..."))

    def test_zero_step_watchdog_kills_hung_subprocess(self) -> None:
        from engines.vision_worker import _run_subprocess_monitored

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            log_path = td_path / "run.log"
            with self.assertRaises(TimeoutError):
                _run_subprocess_monitored(
                    cmd=[sys.executable, "-c", "import time; print('downloading...', flush=True); time.sleep(10)"],
                    cwd=td_path,
                    env=dict(os.environ),
                    log_path=log_path,
                    max_wall_seconds=30,
                    zero_step_timeout_sec=1,
                )

    def test_progress_step_prevents_zero_step_abort(self) -> None:
        from engines.vision_worker import _run_subprocess_monitored

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            log_path = td_path / "run.log"
            rc = _run_subprocess_monitored(
                cmd=[sys.executable, "-c", "import time; print('step=1 loss=0.9', flush=True); time.sleep(1.2); print('done', flush=True)"],
                cwd=td_path,
                env=dict(os.environ),
                log_path=log_path,
                max_wall_seconds=10,
                zero_step_timeout_sec=1,
            )
            self.assertEqual(rc, 0)


class TestModalPrefetchHelpers(unittest.TestCase):
    def _load_modal_vision(self):
        # Provide lightweight stub for modal if not installed in CI
        fake_modal = mock.MagicMock()
        fake_app = mock.MagicMock()
        fake_app.function.return_value = lambda fn: fn
        fake_modal.App.return_value = fake_app
        with mock.patch.dict(sys.modules, {"modal": fake_modal}):
            sys.modules.pop("modal_vision", None)
            import modal_vision
            return modal_vision

    def test_validate_https_url_rejects_http_and_creds(self) -> None:
        mv = self._load_modal_vision()
        mv._validate_https_url("https://zenodo.org/records/1/files/a.zip")
        with self.assertRaises(ValueError):
            mv._validate_https_url("http://zenodo.org/records/1/files/a.zip")
        with self.assertRaises(ValueError):
            mv._validate_https_url("https://user:pass@zenodo.org/a.zip")

    def test_prefetch_batch_local_commits_periodically(self) -> None:
        mv = self._load_modal_vision()
        commits: list[int] = []

        def fake_dl(url, dest_path, expected_sha256=None, max_retries=5, timeout_s=(15.0, 60.0), overwrite=False):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(b"ok")
            return dest_path

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mv, "_resumable_download", side_effect=fake_dl):
                items = [{"url": f"https://example.com/{i}.nii.gz", "dest_rel": f"mri/{i}.nii.gz"} for i in range(5)]
                res = mv._prefetch_batch_local(
                    items=items,
                    cache_root=Path(td),
                    max_workers=2,
                    commit_every=2,
                    commit_fn=lambda: commits.append(1),
                )
        self.assertEqual(res["total"], 5)
        self.assertEqual(res["ok"], 5)
        self.assertEqual(res["failed"], 0)
        # 5 items with commit_every=2 -> 2 periodic commits + 1 final commit = 3
        self.assertEqual(len(commits), 3)


class TestSubmitVisionHardening(unittest.TestCase):
    def test_parse_extra_env(self) -> None:
        from submit_vision import _parse_extra_env

        self.assertEqual(_parse_extra_env(["A=1", "B=x=y"]), {"A": "1", "B": "x=y"})
        with self.assertRaises(ValueError):
            _parse_extra_env(["MISSING_EQ"])

    def test_zip_dir_enforces_size_cap(self) -> None:
        from submit_vision import _zip_dir

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "big.bin").write_bytes(b"a" * 2048)
            with self.assertRaises(ValueError):
                _zip_dir(src, Path(td) / "out.zip", max_bytes=1024)


if __name__ == "__main__":
    unittest.main()
