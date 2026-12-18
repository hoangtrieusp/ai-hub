# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None  # type: ignore[assignment,misc]

_STRIP_ADMIN_ENV = frozenset({"AI_HUB_ADMIN_TOKEN", "ALERT_WEBHOOK_SECRET", "ALERT_WEBHOOK_URL"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTP 3xx redirects so Authorization headers cannot leak."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked to protect Authorization header",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())
_ORIG_URLOPEN = urllib.request.urlopen


def _urlopen_no_redirect(req: urllib.request.Request, timeout: float = 15) -> Any:
    if urllib.request.urlopen is not _ORIG_URLOPEN:
        return urllib.request.urlopen(req, timeout=timeout)
    return _NO_REDIRECT_OPENER.open(req, timeout=timeout)


def _validate_hub_url(raw_url: str) -> str:
    clean = (raw_url or "").strip()
    parsed = urllib.parse.urlparse(clean)
    if not parsed.hostname:
        raise ValueError("AI_HUB_URL must include a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("AI_HUB_URL must not contain embedded credentials")
    is_local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if not (parsed.scheme == "https" or is_local):
        raise ValueError("AI_HUB_URL must use https:// (or http://127.0.0.1 / localhost / [::1])")
    return clean.rstrip("/")


def _open_no_redirect(req: urllib.request.Request, timeout: int = 15, retries: int = 2) -> bytes:
    for attempt in range(max(1, retries)):
        try:
            with _urlopen_no_redirect(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if attempt + 1 < retries and exc.code in (429, 502, 503, 504):
                try:
                    exc.close()
                except Exception:
                    pass
                time.sleep(1.0)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead, http.client.HTTPException):
            if attempt + 1 < retries:
                time.sleep(1.0)
                continue
            raise
    raise RuntimeError("Unreachable retry loop in _open_no_redirect")


def _worker_subprocess_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _STRIP_ADMIN_ENV}
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    repo_root = Path(__file__).resolve().parent
    if load_dotenv is not None:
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

    # P1-12: Require AI_HUB_WORKER_TOKEN up front so Steps 3-4 never silently skip or crash.
    required_keys = ("AI_HUB_URL", "AI_HUB_ADMIN_TOKEN", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")
    missing_required = [k for k in required_keys if not os.environ.get(k, "").strip()]
    if missing_required:
        print("\nHEALTHCHECK FAILED: missing required env vars:", ", ".join(missing_required))
        sys.exit(1)

    try:
        url = _validate_hub_url(os.environ["AI_HUB_URL"])
    except ValueError as exc:
        print(f"\nHEALTHCHECK FAILED: invalid AI_HUB_URL ({exc})")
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

    admin_hdr = {
        "Authorization": f"Bearer {os.environ['AI_HUB_ADMIN_TOKEN'].strip()}",
        "Content-Type": "application/json",
        "User-Agent": "AI-Hub-Test/2.0",
    }

    print("\n=== 3. SECURITY & WORKER API CHECK ===")
    try:
        with _urlopen_no_redirect(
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
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
        print(f"  AUTH_GUARD: FAIL ({e})")
        failures.append(f"AUTH_GUARD request failed: {e}")

    worker_tok = os.environ["AI_HUB_WORKER_TOKEN"].strip()
    try:
        with _urlopen_no_redirect(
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
    except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
        print(f"  WORKER_ADMIN_GUARD: FAIL ({e})")
        failures.append(f"WORKER_ADMIN_GUARD request failed: {e}")

    st: dict[str, Any] | None = None
    try:
        raw_st = _open_no_redirect(urllib.request.Request(f"{url}/status", headers=admin_hdr), timeout=15)
        st = json.loads(raw_st.decode("utf-8"))
    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
        json.JSONDecodeError,
        http.client.IncompleteRead,
        http.client.HTTPException,
        UnicodeDecodeError,
    ) as e:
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
    ).encode("utf-8")
    enq: dict[str, Any] | None = None
    enq_maybe_inserted = False
    try:
        raw_enq = _open_no_redirect(
            urllib.request.Request(f"{url}/jobs", data=payload, headers=admin_hdr, method="POST"),
            timeout=15,
            retries=1,
        )
        enq = json.loads(raw_enq.decode("utf-8"))
    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
        json.JSONDecodeError,
        http.client.IncompleteRead,
        http.client.HTTPException,
        UnicodeDecodeError,
    ) as e:
        print(f"  ENQUEUE: FAIL ({e})")
        failures.append(f"enqueue failed: {e}")
        # If POST /jobs timed out, dropped, or returned 5xx after server-side insert, clean up orphan.
        if not isinstance(e, urllib.error.HTTPError) or e.code >= 500:
            enq_maybe_inserted = True

    enq_status = enq.get("status") if isinstance(enq, dict) else None
    if enq is not None:
        print("  ENQUEUE:", enq_status, job_id)
        if not enq_status:
            failures.append(f"enqueue missing status for {job_id}")
            enq_maybe_inserted = True

    if not enq_status and enq_maybe_inserted:
        try:
            _open_no_redirect(
                urllib.request.Request(
                    f"{url}/command",
                    data=json.dumps({"action": "cancel", "job_id": job_id}).encode("utf-8"),
                    headers=admin_hdr,
                    method="POST",
                ),
                timeout=10,
                retries=1,
            )
            print(f"  ORPHAN_CLEANUP: cancelled {job_id}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as cancel_exc:
            if not (isinstance(cancel_exc, urllib.error.HTTPError) and cancel_exc.code == 404):
                print(f"  ORPHAN_CLEANUP_WARN: {cancel_exc}", file=sys.stderr)

    job_res = None
    if enq_status:
        try:
            res = subprocess.run(
                [sys.executable, str(repo_root / "train_local.py"), "--job-id", job_id],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_worker_subprocess_env(),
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
                raw_job = _open_no_redirect(urllib.request.Request(f"{url}/jobs/{job_id}", headers=admin_hdr), timeout=15)
                job_payload = json.loads(raw_job.decode("utf-8"))
                job_res = job_payload.get("job") if isinstance(job_payload, dict) else None
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                json.JSONDecodeError,
                http.client.IncompleteRead,
                http.client.HTTPException,
                UnicodeDecodeError,
            ) as get_exc:
                print(f"  GET_JOB_ERROR: {get_exc}", file=sys.stderr)
                failures.append(f"GET /jobs/{job_id} failed: {get_exc}")
                job_res = None
            if job_res is None or (isinstance(job_res, dict) and job_res.get("status") in ("queued", "running", "preempted")):
                try:
                    _open_no_redirect(
                        urllib.request.Request(
                            f"{url}/command",
                            data=json.dumps({"action": "cancel", "job_id": job_id}).encode("utf-8"),
                            headers=admin_hdr,
                            method="POST",
                        ),
                        timeout=10,
                    )
                except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as cancel_exc:
                    print(f"  CANCEL_SMOKE_ERROR: {cancel_exc}", file=sys.stderr)
                    failures.append(f"cancel smoke job {job_id} failed: {cancel_exc}")

    print("  FINAL_JOB_STATE:", job_res if job_res else "NOT_FOUND")
    step_raw = job_res.get("current_step") if isinstance(job_res, dict) else None
    try:
        step_ok = step_raw is not None and not isinstance(step_raw, bool) and int(step_raw) == 2
    except (TypeError, ValueError):
        step_ok = False
    smoke_completed = isinstance(job_res, dict) and job_res.get("status") == "completed" and step_ok
    if not smoke_completed:
        failures.append(f"smoke job status={job_res.get('status') if isinstance(job_res, dict) else 'NOT_FOUND'}")

    exp: dict[str, Any] | None = None
    try:
        raw_exp = _open_no_redirect(
            urllib.request.Request(f"{url}/export?project=healthcheck&format=json", headers=admin_hdr),
            timeout=15,
        )
        exp = json.loads(raw_exp.decode("utf-8"))
    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
        json.JSONDecodeError,
        http.client.IncompleteRead,
        http.client.HTTPException,
        UnicodeDecodeError,
    ) as e:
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
    if not smoke_completed:
        print("  SKIPPED: smoke job did not complete in Step 4.")
    elif HfApi is None:
        print("  HF_CHECK_ERROR: huggingface_hub is not installed.")
        failures.append("huggingface_hub is not installed")
    else:
        api = HfApi(token=os.environ["HF_TOKEN"].strip())
        repo_id = os.environ["HF_CKPT_REPO"].strip()
        files: list[str] | None = None
        try:
            # P0-05: Checkpoints are uploaded under ckpts/{job_id}/...
            files = [f for f in api.list_repo_files(repo_id, repo_type="model") if f.startswith(f"ckpts/{job_id}/")]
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
