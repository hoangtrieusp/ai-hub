# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    load_dotenv(repo_root / ".env")
    failures: list[str] = []
    print("=== 1. ENV CHECK ===")
    for k in (
        "AI_HUB_URL",
        "AI_HUB_ADMIN_TOKEN",
        "AI_HUB_WORKER_TOKEN",
        "ALERT_WEBHOOK_SECRET",
        "ALERT_WEBHOOK_URL",
        "HF_TOKEN",
        "HF_CKPT_REPO",
        "GH_REPO",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        v = os.environ.get(k, "").strip()
        print(f"  {k:22s}: {'OK' if v else 'EMPTY'}")

    if not os.environ.get("ALERT_WEBHOOK_URL", "").strip():
        print("  WARN: ALERT_WEBHOOK_URL is unset (fatal/completion alerts will be skipped)")

    required_keys = ("AI_HUB_URL", "AI_HUB_ADMIN_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")
    missing_required = [k for k in required_keys if not os.environ.get(k, "").strip()]
    if missing_required:
        print("\nHEALTHCHECK FAILED: missing required env vars:", ", ".join(missing_required))
        sys.exit(1)

    print("\n=== 2. PY_COMPILE CHECK ===")
    excl = {".venv", "venv", "node_modules", ".git", "__pycache__"}
    py_files = []
    for r, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in excl]
        for f in files:
            if f.endswith(".py"):
                py_files.append(str(Path(r) / f))
    compile_failed = 0
    for py_file in sorted(py_files):
        try:
            res = subprocess.run(
                [sys.executable, "-m", "py_compile", py_file],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            compile_failed += 1
            msg = f"py_compile failed for {py_file}: {exc}"
            print(f"  {msg}")
            failures.append(msg)
            continue
        if res.returncode != 0:
            compile_failed += 1
            raw_err = (res.stderr or res.stdout).strip()
            err = raw_err.splitlines()[-1] if raw_err else f"exit {res.returncode}"
            msg = f"py_compile failed for {py_file}: {err}"
            print(f"  {msg}")
            failures.append(msg)
    print(f"  Compiled {len(py_files) - compile_failed}/{len(py_files)} Python files OK")

    url = os.environ["AI_HUB_URL"].strip().rstrip("/")
    admin_hdr = {
        "Authorization": f"Bearer {os.environ['AI_HUB_ADMIN_TOKEN'].strip()}",
        "Content-Type": "application/json",
        "User-Agent": "AI-Hub-Test/2.0",
    }

    print("\n=== 3. SECURITY & WORKER API CHECK ===")
    try:
        with urllib.request.urlopen(
            urllib.request.Request(
                f"{url}/status",
                headers={"Authorization": "Bearer wrong-token", "User-Agent": "AI-Hub-Test/2.0"},
            ),
            timeout=10,
        ) as resp:
            print(f"  AUTH_GUARD: FAIL (accepted wrong token with HTTP {resp.status}!)")
            failures.append("AUTH_GUARD accepted wrong token")
    except urllib.error.HTTPError as e:
        if e.code != 401:
            print(f"  AUTH_GUARD: FAIL (expected 401, got HTTP {e.code})")
            failures.append(f"AUTH_GUARD expected 401, got {e.code}")
        else:
            print(f"  AUTH_GUARD: OK (rejected wrong token with HTTP {e.code})")
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as e:
        print(f"  AUTH_GUARD: FAIL ({e})")
        failures.append(f"AUTH_GUARD request failed: {e}")

    worker_tok = os.environ.get("AI_HUB_WORKER_TOKEN", "").strip()
    if worker_tok:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(
                    f"{url}/status",
                    headers={"Authorization": f"Bearer {worker_tok}", "User-Agent": "AI-Hub-Test/2.0"},
                ),
                timeout=10,
            ) as resp:
                print(f"  WORKER_ADMIN_GUARD: FAIL (accepted worker token on /status with HTTP {resp.status}!)")
                failures.append("WORKER_ADMIN_GUARD accepted worker token on admin /status")
        except urllib.error.HTTPError as e:
            if e.code != 401:
                print(f"  WORKER_ADMIN_GUARD: FAIL (expected 401, got HTTP {e.code})")
                failures.append(f"WORKER_ADMIN_GUARD expected 401, got {e.code}")
            else:
                print(f"  WORKER_ADMIN_GUARD: OK (rejected worker token on /status with HTTP {e.code})")
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as e:
            print(f"  WORKER_ADMIN_GUARD: FAIL ({e})")
            failures.append(f"WORKER_ADMIN_GUARD request failed: {e}")

    st: dict | None = None
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{url}/status", headers=admin_hdr),
            timeout=15,
        ) as resp:
            st = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.IncompleteRead, UnicodeDecodeError) as e:
        print(f"  D1_QUOTAS: FAIL ({e})")
        failures.append(f"status check failed: {e}")
    if st is not None:
        if isinstance(st, dict) and isinstance(st.get("quotas"), list) and len(st["quotas"]) > 0:
            print(f"  D1_QUOTAS: {len(st['quotas'])} backends online")
        else:
            print("  D1_QUOTAS: FAIL (missing or empty quotas list)")
            failures.append("status response missing non-empty quotas list")

    print("\n=== 4. END-TO-END SMOKE TEST (D1 -> Local GPU [local_4060] -> HF Xet) ===")
    job_id = f"smoke-{int(time.time())}-{os.getpid()}"
    payload = json.dumps(
        {
            "job_id": job_id,
            "project": "healthcheck",
            "stage": "train",
            "priority": 99,
            "target_backend": "local_4060",
            "config": {"model_id": "smoke-test", "global_batch_size": 4, "lr": 1e-4},
            "max_steps": 2,
        }
    ).encode()
    enq: dict | None = None
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{url}/jobs", data=payload, headers=admin_hdr, method="POST"),
            timeout=15,
        ) as resp:
            enq = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.IncompleteRead, UnicodeDecodeError) as e:
        print(f"  ENQUEUE: FAIL ({e})")
        failures.append(f"enqueue failed: {e}")

    enq_status = enq.get("status") if isinstance(enq, dict) else None
    if enq is not None:
        print("  ENQUEUE:", enq_status, job_id)
        if not enq_status:
            failures.append(f"enqueue missing status for {job_id}")

    job_res = None
    if enq_status:
        try:
            res = subprocess.run(
                [sys.executable, str(repo_root / "train_local.py"), "--job-id", job_id],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
            print("  TRAIN_LOCAL_EXIT:", res.returncode)
            if res.returncode != 0:
                print("  STDERR:", res.stderr[-500:])
                failures.append(f"train_local.py exited with {res.returncode}")
        except (subprocess.TimeoutExpired, OSError) as exc:
            print("  TRAIN_LOCAL_ERROR:", exc)
            failures.append(f"train_local.py failed to run: {exc}")
        finally:
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(f"{url}/jobs/{job_id}", headers=admin_hdr),
                    timeout=15,
                ) as resp:
                    job_payload = json.loads(resp.read().decode())
                    job_res = job_payload.get("job") if isinstance(job_payload, dict) else None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.IncompleteRead, UnicodeDecodeError):
                job_res = None
            if job_res is None or (isinstance(job_res, dict) and job_res.get("status") in ("queued", "running", "preempted")):
                try:
                    with urllib.request.urlopen(
                        urllib.request.Request(
                            f"{url}/command",
                            data=json.dumps({"action": "cancel", "job_id": job_id}).encode(),
                            headers=admin_hdr,
                            method="POST",
                        ),
                        timeout=10,
                    ):
                        pass
                except (urllib.error.URLError, TimeoutError, http.client.HTTPException):
                    pass

    print("  FINAL_JOB_STATE:", job_res if job_res else "NOT_FOUND")
    step_raw = job_res.get("current_step") if isinstance(job_res, dict) else None
    try:
        step_ok = step_raw is not None and int(step_raw) == 2
    except (TypeError, ValueError):
        step_ok = False
    if not isinstance(job_res, dict) or job_res.get("status") != "completed" or not step_ok:
        failures.append(f"smoke job status={job_res.get('status') if isinstance(job_res, dict) else 'NOT_FOUND'}")

    exp: dict | None = None
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{url}/export?project=healthcheck&format=json", headers=admin_hdr),
            timeout=15,
        ) as resp:
            exp = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.IncompleteRead, UnicodeDecodeError) as e:
        print(f"  EXPORT_SMOKE_FILTER: FAIL ({e})")
        failures.append(f"export check failed: {e}")

    if exp is not None:
        rows = exp.get("rows") if isinstance(exp, dict) else None
        if not isinstance(rows, list):
            print("  EXPORT_SMOKE_FILTER: FAIL (rows is not a list)")
            failures.append("export response missing rows list")
        else:
            leaked = [r for r in rows if isinstance(r, dict) and str(r.get("job_id", "")).startswith("smoke")]
            print(f"  EXPORT_SMOKE_FILTER: {'OK' if not leaked else f'FAIL ({len(leaked)} leaked)'}")
            if leaked:
                failures.append(f"export leaked {len(leaked)} smoke rows")

    print("\n=== 5. HF REPO CHECK & CLEANUP ===")
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    repo_id = os.environ["HF_CKPT_REPO"].strip()
    files: list[str] | None = None
    try:
        files = [f for f in api.list_repo_files(repo_id, repo_type="model") if f.startswith(f"{job_id}/")]
    except Exception as exc:
        print("  HF_LIST_ERROR:", exc)
        failures.append(f"HF list_repo_files failed: {exc}")

    if files is not None:
        print("  HF_UPLOADED_CKPTS:", files)
        if not files:
            failures.append("no HF checkpoint uploaded for smoke job")
        for f in files:
            try:
                api.delete_file(path_in_repo=f, repo_id=repo_id, repo_type="model")
            except Exception as exc:
                print("  HF_CLEANUP_WARN:", exc)
                failures.append(f"HF cleanup failed for {f}: {exc}")

    if failures:
        print("\nHEALTHCHECK FAILED:", "; ".join(failures))
        sys.exit(1)
    print("\nHEALTHCHECK PASSED")


if __name__ == "__main__":
    main()
