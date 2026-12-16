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
    load_dotenv(".env")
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

    print("\n=== 2. PY_COMPILE CHECK ===")
    excl = {".venv", "venv", "node_modules", ".git", "__pycache__"}
    py_files = []
    for r, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in excl]
        for f in files:
            if f.endswith(".py"):
                py_files.append(str(Path(r) / f))
    subprocess.run([sys.executable, "-m", "py_compile", *py_files], check=True)
    print(f"  Compiled {len(py_files)} Python files OK")

    url = os.environ["AI_HUB_URL"].rstrip("/")
    admin_hdr = {
        "Authorization": f"Bearer {os.environ['AI_HUB_ADMIN_TOKEN']}",
        "Content-Type": "application/json",
        "User-Agent": "AI-Hub-Test/2.0",
    }

    print("\n=== 3. SECURITY & WORKER API CHECK ===")
    try:
        urllib.request.urlopen(
            urllib.request.Request(
                f"{url}/status",
                headers={"Authorization": "Bearer wrong-token", "User-Agent": "AI-Hub-Test/2.0"},
            ),
            timeout=10,
        )
        print("  AUTH_GUARD: FAIL (accepted wrong token!)")
        failures.append("AUTH_GUARD accepted wrong token")
    except urllib.error.HTTPError as e:
        print(f"  AUTH_GUARD: OK (rejected wrong token with HTTP {e.code})")

    st = json.loads(
        urllib.request.urlopen(urllib.request.Request(f"{url}/status", headers=admin_hdr), timeout=15)
        .read()
        .decode()
    )
    print(f"  D1_QUOTAS: {len(st.get('quotas', []))} backends online")

    print("\n=== 4. END-TO-END SMOKE TEST (D1 -> local_4060 -> HF Xet -> Gmail) ===")
    job_id = f"smoke-{int(time.time())}"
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
    enq = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(f"{url}/jobs", data=payload, headers=admin_hdr, method="POST"), timeout=15
        )
        .read()
        .decode()
    )
    print("  ENQUEUE:", enq.get("status"), job_id)

    res = subprocess.run([sys.executable, "train_local.py", "--job-id", job_id], capture_output=True, text=True)
    print("  TRAIN_LOCAL_EXIT:", res.returncode)
    if res.returncode != 0:
        print("  STDERR:", res.stderr[-500:])
        failures.append(f"train_local.py exited with {res.returncode}")

    st2 = json.loads(
        urllib.request.urlopen(urllib.request.Request(f"{url}/status", headers=admin_hdr), timeout=15)
        .read()
        .decode()
    )
    match = [j for j in st2.get("recent_jobs", []) if j["job_id"] == job_id]
    print("  FINAL_JOB_STATE:", match[0] if match else "NOT_FOUND")
    if not match or match[0].get("status") != "completed":
        failures.append(f"smoke job status={match[0].get('status') if match else 'NOT_FOUND'}")

    exp = json.loads(
        urllib.request.urlopen(urllib.request.Request(f"{url}/export?project=healthcheck&format=json", headers=admin_hdr), timeout=15)
        .read()
        .decode()
    )
    leaked = [r for r in exp.get("rows", []) if str(r.get("job_id", "")).startswith("smoke")]
    print(f"  EXPORT_SMOKE_FILTER: {'OK' if not leaked else f'FAIL ({len(leaked)} leaked)'}")
    if leaked:
        failures.append(f"export leaked {len(leaked)} smoke rows")

    print("\n=== 5. HF REPO CHECK & CLEANUP ===")
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = os.environ["HF_CKPT_REPO"]
    files = [f for f in api.list_repo_files(repo_id, repo_type="model") if job_id in f]
    print("  HF_UPLOADED_CKPTS:", files)
    for f in files:
        try:
            api.delete_file(path_in_repo=f, repo_id=repo_id, repo_type="model")
        except Exception as exc:
            print(f"  HF_CLEANUP_WARN ({f}): {exc}")

    if failures:
        print("\nHEALTHCHECK FAILED:", "; ".join(failures))
        sys.exit(1)
    print("\nHEALTHCHECK PASSED")


if __name__ == "__main__":
    main()
