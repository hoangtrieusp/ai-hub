# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Garbage collector for orphaned Hugging Face checkpoints and vision bundles.

Defaults to --dry-run (safe read-only inspection). Pass --apply to delete
orphaned files in a single atomic commit via Hugging Face Hub `create_commit`.
Uses GET /jobs/active-ids (with /status fallback) so active jobs outside the
top-20 recent window are never misclassified as orphans.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cli import hub_request, is_valid_hub_url, redact_secrets

_TERMINAL_CLEANUP_STATUSES = frozenset({"failed", "cancelled", "pruned"})
_MANAGED_PREFIXES = ("ckpts/", "vision_bundles/")


def find_orphaned_paths(
    repo_files: Iterable[str],
    active_job_ids: set[str],
    cleanup_job_ids: set[str] | None = None,
) -> list[str]:
    """Identify HF repo files under managed prefixes belonging to dead/cleanup jobs."""
    orphans: list[str] = []
    for path in sorted(repo_files):
        norm = path.lstrip("/")
        if not norm.startswith(_MANAGED_PREFIXES):
            continue
        parts = norm.split("/")
        if len(parts) < 3 or any(seg in ("", ".", "..") for seg in parts):
            continue
        job_id = parts[1]
        if job_id in active_job_ids:
            continue
        if cleanup_job_ids is None or job_id in cleanup_job_ids:
            orphans.append(norm)
    return orphans


def fetch_active_job_ids(hub_url: str, admin_token: str) -> tuple[set[str], bool]:
    """Fetch complete active job ID set from /jobs/active-ids, falling back to /status."""
    try:
        res: dict[str, Any] = hub_request(hub_url, "/jobs/active-ids", token=admin_token)
        if isinstance(res.get("active_job_ids"), list):
            return {str(jid) for jid in res["active_job_ids"] if jid}, bool(res.get("truncated", False))
    except Exception:
        pass

    status_data: dict[str, Any] = hub_request(hub_url, "/status", token=admin_token)
    active_ids: set[str] = set()
    for key in ("runnable", "recent_jobs", "blocked_jobs", "blocked"):
        for job in status_data.get(key) or []:
            jid = str(job.get("job_id") or "")
            st = str(job.get("status") or "")
            if jid and st not in _TERMINAL_CLEANUP_STATUSES:
                active_ids.add(jid)
    # Fallback to /status only returns a bounded window; mark truncated=True so --apply refuses to delete.
    return active_ids, True


def delete_hf_paths_batch(repo_id: str, paths: list[str], token: str, repo_type: str = "model") -> int:
    """Delete HF paths in a single commit, falling back to per-file deletion."""
    if not paths:
        return 0
    from huggingface_hub import CommitOperationDelete, HfApi

    api = HfApi(token=token)
    try:
        ops = [CommitOperationDelete(path_in_repo=p) for p in paths]
        api.create_commit(
            repo_id=repo_id,
            repo_type=repo_type,
            operations=ops,
            commit_message=f"chore(gc): prune {len(paths)} orphaned ai-hub artifacts",
        )
        return len(paths)
    except Exception:
        deleted = 0
        for p in paths:
            api.delete_file(path_in_repo=p, repo_id=repo_id, repo_type=repo_type)
            deleted += 1
        return deleted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune orphaned ai-hub artifacts on Hugging Face Hub")
    parser.add_argument("--hub-url", default=os.environ.get("AI_HUB_URL", ""))
    parser.add_argument("--admin-token", default=os.environ.get("AI_HUB_ADMIN_TOKEN", ""))
    parser.add_argument("--hf-repo", default=os.environ.get("HF_CKPT_REPO", ""))
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--repo-type", default="model", choices=("model", "dataset"))
    parser.add_argument("--apply", action="store_true", help="Actually delete orphaned files (default: dry-run)")
    args = parser.parse_args(argv)

    if not args.hub_url or not args.admin_token:
        print("[gc] ERROR: AI_HUB_URL and AI_HUB_ADMIN_TOKEN are required", file=sys.stderr)
        return 1
    if not is_valid_hub_url(args.hub_url):
        print("[gc] ERROR: AI_HUB_URL must use https:// (or loopback)", file=sys.stderr)
        return 1
    if not args.hf_repo or not args.hf_token:
        print("[gc] ERROR: HF_CKPT_REPO and HF_TOKEN are required", file=sys.stderr)
        return 1

    try:
        active_ids, truncated = fetch_active_job_ids(args.hub_url, args.admin_token)
        if truncated and args.apply:
            print(
                "[gc] ERROR: Active job list was truncated (>1000 active jobs); refusing --apply for safety.",
                file=sys.stderr,
            )
            return 1

        from huggingface_hub import HfApi

        api = HfApi(token=args.hf_token)
        repo_files = api.list_repo_files(repo_id=args.hf_repo, repo_type=args.repo_type)
        orphans = find_orphaned_paths(repo_files, active_ids)
        deleted = 0
        if args.apply and orphans:
            deleted = delete_hf_paths_batch(args.hf_repo, orphans, args.hf_token, repo_type=args.repo_type)
        print(
            json.dumps(
                {
                    "dry_run": not args.apply,
                    "repo_id": args.hf_repo,
                    "active_jobs_protected": len(active_ids),
                    "active_list_truncated": truncated,
                    "orphaned_count": len(orphans),
                    "deleted_count": deleted,
                    "sample_orphans": orphans[:20],
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(f"[gc] ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
