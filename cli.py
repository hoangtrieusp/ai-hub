# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Unified CLI for ai-hub (`aihub`).

Provides a single entrypoint for status checks, job submission, cancellation,
quota management, dry-run VRAM/cost preflight, evaluation, export, and GC.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-+/=]+|hf_[A-Za-z0-9]{10,}|gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9\-_]{10,})",
    re.IGNORECASE,
)

_RATES_PER_SEC: dict[str, float] = {
    "local_4060": 0.0,
    "kaggle_t4": 0.0,
    "kaggle_tpu": 0.0,
    "molab_96g": 0.0,
    "colab_t4": 0.0,
    "gh_actions": 0.0,
    "lightning_t4": 0.0,
    "modal_l4": 0.00022,
    "modal_a100": 0.00064,
}


def redact_secrets(text: str) -> str:
    """Mask bearer tokens and API keys before printing to stdout/stderr."""
    out = _SECRET_RE.sub("[REDACTED]", str(text))
    for env_key in ("AI_HUB_ADMIN_TOKEN", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 6:
            out = out.replace(val, "[REDACTED]")
    return out


def _load_env() -> None:
    if load_dotenv is not None:
        env_path = Path(".env")
        if env_path.is_file():
            load_dotenv(env_path, override=False)


def _hub_config(args: argparse.Namespace) -> tuple[str, str]:
    hub_url = (getattr(args, "hub_url", None) or os.environ.get("AI_HUB_URL") or "").strip().rstrip("/")
    token = (getattr(args, "admin_token", None) or os.environ.get("AI_HUB_ADMIN_TOKEN") or "").strip()
    if not hub_url:
        raise ValueError("AI_HUB_URL is required (set env or pass --hub-url)")
    if not hub_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ValueError("AI_HUB_URL must use https:// (or localhost for local dev)")
    return hub_url, token


def hub_request(
    hub_url: str,
    path: str,
    *,
    method: str = "GET",
    token: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Perform an authenticated JSON request against the Control Plane."""
    url = f"{hub_url.rstrip('/')}{path}"
    headers = {"Accept": "application/json", "User-Agent": "ai-hub-cli/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        finally:
            exc.close()
        raise RuntimeError(f"HTTP {exc.code} on {method} {path}: {redact_secrets(body)}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error on {method} {path}: {redact_secrets(str(exc.reason))}") from None


def _cmd_healthz(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    res = hub_request(hub_url, "/healthz", method="GET", token=token if args.deep else "")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def _cmd_status(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    if not token:
        raise ValueError("AI_HUB_ADMIN_TOKEN is required for /status")
    res = hub_request(hub_url, "/status", method="GET", token=token)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    runnable = res.get("runnable") or []
    recent = res.get("recent_jobs") or []
    quotas = res.get("quotas") or []
    print(f"Runnable jobs: {len(runnable)} | Recent jobs: {len(recent)}")
    for j in recent[: args.limit]:
        print(
            f"  [{j.get('status','?'):10s}] {j.get('job_id','?')} "
            f"engine={j.get('engine','?')} backend={j.get('target_backend','?')} "
            f"step={j.get('current_step',0)}/{j.get('max_steps',0)}"
        )
    if quotas:
        print("\nBackend Quotas:")
        for q in quotas:
            print(
                f"  {q.get('backend','?'):14s} used_sec={q.get('used_sec',0)} "
                f"used_cents={q.get('used_cents',0)}/{q.get('monthly_limit_cents',0)}"
            )
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    if not token:
        raise ValueError("AI_HUB_ADMIN_TOKEN is required for POST /jobs")
    if args.config_file:
        cfg = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("--config-file must contain a JSON object")
    else:
        cfg = json.loads(args.config_json) if args.config_json else {}
    payload: dict[str, Any] = {
        "job_id": args.job_id,
        "project": args.project,
        "stage": args.stage,
        "engine": args.engine,
        "task_type": args.task_type,
        "target_backend": args.backend,
        "max_steps": args.max_steps,
        "priority": args.priority,
        "config": cfg,
    }
    if args.fallback_backend:
        payload["fallback_backend"] = args.fallback_backend
    if args.study_id:
        payload["study_id"] = args.study_id
    if args.dry_run:
        est_cost = round(_RATES_PER_SEC.get(args.backend, 0.0) * args.est_seconds * 100.0, 2)
        print(json.dumps({"dry_run": True, "estimated_cost_cents": est_cost, "payload": payload}, indent=2))
        return 0
    res = hub_request(hub_url, "/jobs", method="POST", token=token, payload=payload)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_job_action(args: argparse.Namespace, action: str) -> int:
    hub_url, token = _hub_config(args)
    if not token:
        raise ValueError("AI_HUB_ADMIN_TOKEN is required for /command")
    payload = {"action": action, "job_id": args.job_id}
    res = hub_request(hub_url, "/command", method="POST", token=token, payload=payload)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_quotas(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    if not token:
        raise ValueError("AI_HUB_ADMIN_TOKEN is required for quota operations")
    if args.set_backend:
        payload: dict[str, Any] = {"backend": args.set_backend}
        if args.monthly_limit_cents is not None:
            payload["monthly_limit_cents"] = args.monthly_limit_cents
        if args.weekly_limit_sec is not None:
            payload["weekly_limit_sec"] = args.weekly_limit_sec
        if args.monthly_limit_sec is not None:
            payload["monthly_limit_sec"] = args.monthly_limit_sec
        if args.reset_usage:
            payload["reset_usage"] = True
        res = hub_request(hub_url, "/admin/quotas", method="POST", token=token, payload=payload)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    res = hub_request(hub_url, "/status", method="GET", token=token)
    print(json.dumps(res.get("quotas") or [], indent=2, ensure_ascii=False))
    return 0


def _cmd_events(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    if not token:
        raise ValueError("AI_HUB_ADMIN_TOKEN is required for /events")
    qs = urllib.parse.urlencode({k: v for k, v in {"job_id": args.job_id, "limit": str(args.limit)}.items() if v})
    res = hub_request(hub_url, f"/events?{qs}", method="GET", token=token)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    from engines.registry import check_backend_allowed, check_stage_allowed, resolve_engine

    entry = resolve_engine(args.engine, args.task_type)
    backend_ok = check_backend_allowed(entry, args.backend)
    stage_ok = check_stage_allowed(entry, args.stage)
    est_cost_cents = round(_RATES_PER_SEC.get(args.backend, 0.0) * max(0, args.est_seconds) * 100.0, 2)
    out = {
        "dry_run": True,
        "resolved_task_type": entry.task_type,
        "family": entry.family,
        "modality": entry.modality,
        "execution_mode": entry.execution_mode,
        "min_vram_gb": entry.min_vram_gb,
        "backend": args.backend,
        "backend_allowed": backend_ok,
        "stage": args.stage,
        "stage_allowed": stage_ok,
        "estimated_cost_cents": est_cost_cents,
        "ready": bool(backend_ok and stage_ok),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["ready"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aihub", description="Unified Control Plane & ML Ops CLI for ai-hub")
    p.add_argument("--hub-url", default=None, help="Override AI_HUB_URL")
    p.add_argument("--admin-token", default=None, help="Override AI_HUB_ADMIN_TOKEN")
    sub = p.add_subparsers(dest="command", required=True)

    sp_h = sub.add_parser("healthz", help="Check Control Plane health")
    sp_h.add_argument("--deep", action="store_true", help="Include auth-gated D1 readiness check")

    sp_s = sub.add_parser("status", help="Show runnable/recent jobs and backend quotas")
    sp_s.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_s.add_argument("--limit", type=int, default=15, help="Max recent jobs to print")

    sp_sub = sub.add_parser("submit", help="Submit a training/eval job to Control Plane")
    sp_sub.add_argument("--job-id", required=True)
    sp_sub.add_argument("--project", required=True)
    sp_sub.add_argument("--stage", default="train")
    sp_sub.add_argument("--engine", default="qlora")
    sp_sub.add_argument("--task-type", default="sft_lora")
    sp_sub.add_argument("--backend", default="local_4060")
    sp_sub.add_argument("--fallback-backend", default=None)
    sp_sub.add_argument("--study-id", default=None)
    sp_sub.add_argument("--max-steps", type=int, default=500)
    sp_sub.add_argument("--priority", type=int, default=0)
    sp_sub.add_argument("--config-json", default=None)
    sp_sub.add_argument("--config-file", default=None)
    sp_sub.add_argument("--est-seconds", type=int, default=1800)
    sp_sub.add_argument("--dry-run", action="store_true")

    for act in ("cancel", "pause", "resume", "retry"):
        sp_a = sub.add_parser(act, help=f"Send '{act}' command for a job")
        sp_a.add_argument("job_id")

    sp_q = sub.add_parser("quotas", help="Inspect or update backend quotas")
    sp_q.add_argument("--set-backend", default=None, help="Backend name to update via POST /admin/quotas")
    sp_q.add_argument("--monthly-limit-cents", type=int, default=None)
    sp_q.add_argument("--weekly-limit-sec", type=int, default=None)
    sp_q.add_argument("--monthly-limit-sec", type=int, default=None)
    sp_q.add_argument("--reset-usage", action="store_true")

    sp_e = sub.add_parser("events", help="Inspect immutable job_events audit log")
    sp_e.add_argument("--job-id", default=None)
    sp_e.add_argument("--limit", type=int, default=50)

    sp_d = sub.add_parser("dry-run", help="Validate engine/backend/stage routing and estimate cost locally")
    sp_d.add_argument("--engine", default="qlora")
    sp_d.add_argument("--task-type", default=None)
    sp_d.add_argument("--backend", default="local_4060")
    sp_d.add_argument("--stage", default="train")
    sp_d.add_argument("--est-seconds", type=int, default=3600)

    return p


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "healthz":
            return _cmd_healthz(args)
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "submit":
            return _cmd_submit(args)
        if args.command in ("cancel", "pause", "resume", "retry"):
            return _cmd_job_action(args, args.command)
        if args.command == "quotas":
            return _cmd_quotas(args)
        if args.command == "events":
            return _cmd_events(args)
        if args.command == "dry-run":
            return _cmd_dry_run(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        print(f"[aihub] ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
