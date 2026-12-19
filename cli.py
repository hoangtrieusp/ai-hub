# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Unified Control Plane & ML Ops CLI for ai-hub (`aihub`).

Commands:
  aihub healthz [--deep] [--json]       Check Worker & D1 health + latency
  aihub doctor [--json]                 Self-diagnose .env, Worker, D1, GPU & HF setup
  aihub status [--json]                 Show cluster KPIs, runnable & recent jobs
  aihub watch [job_id] [--interval 5]   Live-poll a job (or cluster) with progress & ETA
  aihub submit ...                      Submit a new job to the Control Plane
  aihub cancel|pause|resume|retry <id>  Control a job's lifecycle
  aihub quotas [--set ...] [--json]     View or update backend quotas
  aihub events [--job-id ...] [--json]  View immutable audit event log (cursor-paged)
  aihub dry-run ... [--json]            Validate engine/backend/stage & estimate cost
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None

_SECRET_RE = re.compile(
    r"(Bearer\s+\S+|hf_[A-Za-z0-9]{10,}|gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"sk-[A-Za-z0-9\-_]{10,}|gsk_[A-Za-z0-9]{10,}|"
    r"(?:token|api_key|secret|password)=[^\s&]+|https?://[^\s/@:]+:[^\s/@]+@)",
    re.IGNORECASE,
)

_RATES_PER_SEC: dict[str, float] = {
    "local_4060": 0.0,
    "kaggle_t4": 0.0,
    "kaggle_tpu": 0.0,
    "colab_t4": 0.0,
    "gh_actions": 0.0,
    "modal_t4": 0.000164,
    "modal_l4": 0.000222,
    "modal_a10g": 0.000306,
    "modal_l40s": 0.000542,
    "modal_a100": 0.000694,
    "modal_a100_80": 0.000972,
    "modal_h100": 0.001097,
}

_HTTP_HINTS: dict[int, str] = {
    400: "Check your parameters or JSON config payload; run 'aihub dry-run' to validate.",
    401: "Verify AI_HUB_ADMIN_TOKEN in .env or run 'aihub doctor'.",
    403: "Token lacks admin privileges for this route.",
    404: "Resource or job_id not found; inspect active jobs with 'aihub status'.",
    409: "Current job state forbids this transition (e.g., retry on running job or resume on non-paused job).",
    429: "Rate limit hit; wait a moment and retry.",
}

_TERMINAL_STATES = frozenset({"completed", "failed", "cancelled", "pruned"})
_SESSION: Any = None


def redact_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _use_color() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _color(text: str, code: str) -> str:
    if not _use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def fmt_table(headers: list[str], rows: list[list[Any]]) -> str:
    str_rows = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in str_rows:
        for i, cell in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    line_fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out = [line_fmt.format(*headers), "  ".join("-" * w for w in widths)]
    for r in str_rows:
        padded = r + [""] * (len(widths) - len(r))
        out.append(line_fmt.format(*padded[: len(widths)]))
    return "\n".join(out)


def fmt_duration(sec: float | int) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        env_file = Path.cwd() / ".env"
        if env_file.is_file():
            load_dotenv(env_file, override=False)
    except Exception:
        pass


def is_valid_hub_url(hub_url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(hub_url)
    except Exception:
        return False
    if parsed.username or parsed.password or not parsed.hostname:
        return False
    if parsed.scheme == "https":
        return True
    return parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked ({code})", headers, fp)


def _hub_config(args: argparse.Namespace) -> tuple[str, str]:
    hub_url = (getattr(args, "hub_url", None) or os.environ.get("AI_HUB_URL") or "").strip().rstrip("/")
    token = (getattr(args, "admin_token", None) or os.environ.get("AI_HUB_ADMIN_TOKEN") or "").strip()
    if not hub_url:
        raise SystemExit("[aihub] ERROR: AI_HUB_URL is not set. Set it in .env or pass --hub-url.\nHint: Run 'aihub doctor' to check your configuration.")
    if not is_valid_hub_url(hub_url):
        raise SystemExit("[aihub] ERROR: AI_HUB_URL must use https:// (or exact loopback http://127.0.0.1|localhost).")
    return hub_url, token


def _get_http_session() -> Any:
    global _SESSION
    if _requests is None:
        return None
    if _SESSION is None:
        sess = _requests.Session()
        adapter = _requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _SESSION = sess
    return _SESSION


def format_http_error(code: int, body: str) -> str:
    hint = _HTTP_HINTS.get(code, "Inspect Worker logs or run 'aihub healthz --deep'.")
    return f"HTTP {code}: {redact_secrets(body[:300])}\nHint: {hint}"


def hub_request(
    hub_url: str,
    path: str,
    *,
    method: str = "GET",
    token: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 20.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    url = f"{hub_url.rstrip('/')}{path}"
    headers = {"Accept": "application/json", "User-Agent": "ai-hub-cli/2.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        headers["Content-Type"] = "application/json"

    sess = _get_http_session()
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            if sess is not None:
                resp = sess.request(
                    method=method,
                    url=url,
                    headers=headers,
                    json=payload if payload is not None else None,
                    timeout=(5.0, timeout),
                    allow_redirects=False,
                )
                try:
                    if resp.status_code in (429, 502, 503, 504) and attempt < max_retries:
                        retry_after = float(resp.headers.get("Retry-After", "0") or "0")
                        delay = max(retry_after, random.uniform(0.2, min(4.0, 0.5 * (2**attempt))))
                        time.sleep(delay)
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(format_http_error(resp.status_code, resp.text))
                    raw = resp.text.strip()
                    return json.loads(raw) if raw else {}
                finally:
                    resp.close()
            else:
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                opener = urllib.request.build_opener(_NoRedirectHandler())
                with opener.open(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace").strip()
                    return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            exc.close()
            if exc.code in (429, 502, 503, 504) and attempt < max_retries:
                time.sleep(random.uniform(0.2, min(4.0, 0.5 * (2**attempt))))
                continue
            raise RuntimeError(format_http_error(exc.code, body)) from None
        except RuntimeError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(random.uniform(0.2, min(3.0, 0.4 * (2**attempt))))
                continue
            raise RuntimeError(
                f"Network error contacting {hub_url}: {redact_secrets(str(exc))}\n"
                "Hint: Verify AI_HUB_URL, internet connectivity, or run 'aihub doctor'."
            ) from None
    raise RuntimeError(f"Request failed: {last_exc}")


def _cmd_healthz(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    path = "/healthz?deep=1" if args.deep else "/healthz"
    t0 = time.monotonic()
    res = hub_request(hub_url, path, method="GET", token=token if args.deep else "")
    rtt_ms = round((time.monotonic() - t0) * 1000.0, 1)
    res["rtt_ms"] = rtt_ms
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status_str = _color("HEALTHY", "32") if res.get("ok") else _color("DEGRADED", "31")
        extra = f" | d1_ok={res.get('d1_ok')} ({res.get('d1_latency_ms')} ms)" if args.deep else ""
        print(f"Control Plane: {status_str} | rtt={rtt_ms} ms{extra}")
    return 0 if res.get("ok") else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[dict[str, Any]] = []

    def _add(name: str, status: str, detail: str, hint: str = "") -> None:
        checks.append({"check": name, "status": status, "detail": detail, "hint": hint})

    env_path = Path.cwd() / ".env"
    _add(".env file", "PASS" if env_path.is_file() else "WARN", str(env_path) if env_path.is_file() else "Not found in cwd", "" if env_path.is_file() else "Create .env from .env.example")

    hub_url = (getattr(args, "hub_url", None) or os.environ.get("AI_HUB_URL") or "").strip().rstrip("/")
    token = (getattr(args, "admin_token", None) or os.environ.get("AI_HUB_ADMIN_TOKEN") or "").strip()
    if hub_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        _add("AI_HUB_URL", "PASS", hub_url)
    else:
        _add("AI_HUB_URL", "FAIL", "Missing or non-HTTPS", "Set AI_HUB_URL=https://<worker>.workers.dev in .env")

    if token:
        _add("AI_HUB_ADMIN_TOKEN", "PASS", f"set (len={len(token)})")
    else:
        _add("AI_HUB_ADMIN_TOKEN", "WARN", "Not set", "Set AI_HUB_ADMIN_TOKEN in .env for authenticated commands")

    if hub_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        t0 = time.monotonic()
        try:
            hz = hub_request(hub_url, "/healthz?deep=1" if token else "/healthz", token=token, timeout=10.0, max_retries=0)
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            d1_info = f", d1={hz.get('d1_latency_ms')}ms" if "d1_ok" in hz else ""
            _add("Worker /healthz", "PASS" if hz.get("ok") else "FAIL", f"ok ({ms} ms{d1_info})")
        except Exception as exc:
            _add("Worker /healthz", "FAIL", redact_secrets(str(exc)).splitlines()[0], "Check Worker deployment & token")

    _add("Python", "PASS", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    has_requests = importlib.util.find_spec("requests") is not None
    _add("HTTP keep-alive", "PASS" if has_requests else "WARN", "requests.Session active" if has_requests else "urllib fallback", "" if has_requests else "pip install requests for faster keep-alive")

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                _add("PyTorch / CUDA", "PASS", f"{torch.__version__} | {gpu} ({vram:.1f} GB)")
            else:
                _add("PyTorch / CUDA", "WARN", f"{torch.__version__} | CPU only")
        except Exception as exc:
            _add("PyTorch / CUDA", "WARN", f"import error: {exc}")
    else:
        _add("PyTorch / CUDA", "WARN", "torch not installed (OK for CLI-only machine)")

    has_hf = importlib.util.find_spec("huggingface_hub") is not None
    has_xet = importlib.util.find_spec("hf_xet") is not None
    hf_tok = bool(os.environ.get("HF_TOKEN"))
    _add("Hugging Face", "PASS" if has_hf else "WARN", f"hub={has_hf} xet={has_xet} token={'set' if hf_tok else 'unset'}")

    failed = any(c["status"] == "FAIL" for c in checks)
    if args.json:
        print(json.dumps({"ok": not failed, "checks": checks}, indent=2, ensure_ascii=False))
    else:
        rows = []
        for c in checks:
            st = c["status"]
            st_fmt = _color(st, "32") if st == "PASS" else (_color(st, "33") if st == "WARN" else _color(st, "31"))
            rows.append([c["check"], st_fmt, c["detail"], c["hint"]])
        print(fmt_table(["Check", "Status", "Detail", "Hint"], rows))
    return 1 if failed else 0


def _cmd_status(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    data = hub_request(hub_url, "/status", method="GET", token=token)
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return 0
    counts = data.get("counts") or {}
    runnable = data.get("runnable") or []
    recent = data.get("recent_jobs") or []
    quotas = data.get("quotas") or []
    if counts:
        kpi = (
            f"Queued={counts.get('queued', 0)}  Running={counts.get('running', 0)}  "
            f"Completed={counts.get('completed', 0)}  Failed={counts.get('failed', 0)}  "
            f"Paused={counts.get('paused', 0)}"
        )
        print(f"KPIs: {kpi}")
    else:
        print(f"Runnable: {len(runnable)} | Recent: {len(recent)} | Quotas: {len(quotas)}")

    jobs_to_show = recent[:20] if recent else runnable[:20]
    if jobs_to_show:
        rows = []
        for j in jobs_to_show:
            step_s = f"{j.get('current_step', 0)}/{j.get('max_steps') or '-'}"
            loss = j.get("best_val_loss")
            ev = j.get("eval_score")
            metric = f"eval={ev:.4f}" if isinstance(ev, (int, float)) else (f"loss={loss:.4f}" if isinstance(loss, (int, float)) else "-")
            rows.append([
                j.get("job_id", ""),
                j.get("status", ""),
                j.get("stage", ""),
                j.get("running_backend") or j.get("target_backend", ""),
                step_s,
                metric,
            ])
        print(fmt_table(["Job ID", "Status", "Stage", "Backend", "Steps", "Metric"], rows))
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    interval = max(1.0, float(args.interval))
    max_polls = int(args.max_polls)
    start_ts = time.monotonic()
    last_key = ""
    polls = 0
    first_step: int | None = None
    first_step_ts: float | None = None

    try:
        while max_polls <= 0 or polls < max_polls:
            polls += 1
            elapsed = time.monotonic() - start_ts
            if args.job_id:
                raw_resp = hub_request(hub_url, f"/jobs/{urllib.parse.quote(args.job_id, safe='')}", method="GET", token=token)
                job = raw_resp.get("job") if isinstance(raw_resp.get("job"), dict) else raw_resp
                st = str(job.get("status") or "unknown")
                cur = int(job.get("current_step") or 0)
                mx = int(job.get("max_steps") or 0)
                if cur > 0 and first_step is None:
                    first_step = cur
                    first_step_ts = time.monotonic()
                eta_str = "-"
                if mx > 0 and cur > (first_step or 0) and first_step_ts is not None:
                    rate = (cur - first_step) / max(0.1, time.monotonic() - first_step_ts)
                    if rate > 0:
                        eta_str = fmt_duration((mx - cur) / rate)
                key = f"{st}:{cur}:{job.get('best_val_loss')}:{job.get('eval_score')}"
                if args.json:
                    print(json.dumps({"elapsed_sec": round(elapsed, 1), "eta": eta_str, "job": job}, ensure_ascii=False), flush=True)
                elif key != last_key or polls == 1:
                    pct = f"{(cur / mx * 100):.0f}%" if mx > 0 else "-"
                    print(
                        f"[{fmt_duration(elapsed)}] {args.job_id} status={st} step={cur}/{mx or '-'} ({pct}) eta={eta_str}",
                        flush=True,
                    )
                last_key = key
                if st in _TERMINAL_STATES:
                    return 0 if st == "completed" else 1
            else:
                data = hub_request(hub_url, "/status", method="GET", token=token)
                counts = data.get("counts") or {}
                if args.json:
                    print(json.dumps({"elapsed_sec": round(elapsed, 1), "counts": counts}, ensure_ascii=False), flush=True)
                else:
                    print(
                        f"[{fmt_duration(elapsed)}] queued={counts.get('queued', 0)} running={counts.get('running', 0)} "
                        f"completed={counts.get('completed', 0)} failed={counts.get('failed', 0)}",
                        flush=True,
                    )
            if max_polls > 0 and polls >= max_polls:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        return 130
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    config: dict[str, Any] = {}
    if args.config_file:
        config = json.loads(Path(args.config_file).read_text(encoding="utf-8"))
    elif args.config:
        config = json.loads(args.config)
    if args.engine:
        config.setdefault("engine", args.engine)
    if args.task_type:
        config.setdefault("task_type", args.task_type)
    payload: dict[str, Any] = {
        "job_id": args.job_id,
        "project": args.project,
        "stage": args.stage,
        "target_backend": args.backend,
        "priority": args.priority,
        "max_steps": args.max_steps,
        "config": config,
    }
    if args.fallback:
        payload["fallback_backend"] = args.fallback
    if args.parent_job_id:
        payload["parent_job_id"] = args.parent_job_id
    res = hub_request(hub_url, "/jobs", method="POST", token=token, payload=payload)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_job_action(args: argparse.Namespace, action: str) -> int:
    hub_url, token = _hub_config(args)
    payload: dict[str, Any] = {"job_id": args.job_id, "action": action}
    if action == "retry" and getattr(args, "backend", None):
        payload["target_backend"] = args.backend
    res = hub_request(hub_url, "/command", method="POST", token=token, payload=payload)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_quotas(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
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
    data = hub_request(hub_url, "/status", method="GET", token=token)
    quotas = data.get("quotas") or []
    if args.json:
        print(json.dumps(quotas, indent=2, ensure_ascii=False))
    else:
        rows = []
        for q in quotas:
            used_s = fmt_duration(q.get("used_sec") or 0)
            lim_s = fmt_duration(q.get("weekly_limit_sec") or q.get("monthly_limit_sec") or 0)
            usd = f"${(q.get('used_cents') or 0)/100:.2f} / ${(q.get('monthly_limit_cents') or 0)/100:.2f}"
            rows.append([q.get("backend", ""), f"{used_s} / {lim_s}", usd])
        print(fmt_table(["Backend", "Compute Time", "Budget (USD)"], rows))
    return 0


def _cmd_events(args: argparse.Namespace) -> int:
    hub_url, token = _hub_config(args)
    params: dict[str, str] = {"limit": str(args.limit)}
    if args.job_id:
        params["job_id"] = args.job_id
    if args.cursor:
        params["cursor"] = args.cursor
    qs = urllib.parse.urlencode(params)
    res = hub_request(hub_url, f"/events?{qs}", method="GET", token=token)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        events = res.get("events") or []
        rows = [[e.get("event_id"), e.get("job_id"), e.get("event_type"), e.get("actor"), (e.get("details_json") or "")[:60]] for e in events]
        print(fmt_table(["ID", "Job ID", "Event", "Actor", "Details"], rows))
        if res.get("next_cursor"):
            print(f"Next page: aihub events --cursor {res['next_cursor']}")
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
    sp_h.add_argument("--deep", action="store_true", help="Include auth-gated D1 readiness check (?deep=1)")
    sp_h.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_h.set_defaults(func=_cmd_healthz)

    sp_doc = sub.add_parser("doctor", help="Diagnose .env, Control Plane, D1, GPU & Hugging Face setup")
    sp_doc.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_doc.set_defaults(func=_cmd_doctor)

    sp_s = sub.add_parser("status", help="Show jobs, KPIs, and quota status")
    sp_s.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_s.set_defaults(func=_cmd_status)

    sp_w = sub.add_parser("watch", help="Live-poll a job or cluster status with ETA")
    sp_w.add_argument("job_id", nargs="?", default=None, help="Optional job_id to watch until terminal state")
    sp_w.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    sp_w.add_argument("--max-polls", type=int, default=0, help="Stop after N polls (0 = unlimited)")
    sp_w.add_argument("--json", action="store_true", help="Output NDJSON per poll")
    sp_w.set_defaults(func=_cmd_watch)

    sp_sub = sub.add_parser("submit", help="Submit a new job")
    sp_sub.add_argument("--job-id", required=True)
    sp_sub.add_argument("--project", required=True)
    sp_sub.add_argument("--stage", default="train")
    sp_sub.add_argument("--backend", default="kaggle_t4")
    sp_sub.add_argument("--fallback", default=None)
    sp_sub.add_argument("--engine", default=None)
    sp_sub.add_argument("--task-type", default=None)
    sp_sub.add_argument("--priority", type=int, default=10)
    sp_sub.add_argument("--max-steps", type=int, default=100)
    sp_sub.add_argument("--parent-job-id", default=None)
    sp_sub.add_argument("--config", default=None, help="Inline JSON config string")
    sp_sub.add_argument("--config-file", default=None, help="Path to JSON config file")
    sp_sub.set_defaults(func=_cmd_submit)

    for act in ("cancel", "pause", "resume", "retry"):
        sp_a = sub.add_parser(act, help=f"{act.capitalize()} a job")
        sp_a.add_argument("job_id")
        if act == "retry":
            sp_a.add_argument("--backend", default=None, help="Optional new target_backend")
        sp_a.set_defaults(func=lambda a, _act=act: _cmd_job_action(a, _act))

    sp_q = sub.add_parser("quotas", help="Inspect or update backend quotas")
    sp_q.add_argument("--set", dest="set_backend", default=None, help="Backend name to update")
    sp_q.add_argument("--monthly-limit-cents", type=int, default=None)
    sp_q.add_argument("--weekly-limit-sec", type=int, default=None)
    sp_q.add_argument("--monthly-limit-sec", type=int, default=None)
    sp_q.add_argument("--reset-usage", action="store_true")
    sp_q.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_q.set_defaults(func=_cmd_quotas)

    sp_e = sub.add_parser("events", help="List job audit events")
    sp_e.add_argument("--job-id", default=None)
    sp_e.add_argument("--limit", type=int, default=30)
    sp_e.add_argument("--cursor", default=None, help="Pagination cursor from previous response")
    sp_e.add_argument("--json", action="store_true", help="Output raw JSON")
    sp_e.set_defaults(func=_cmd_events)

    sp_d = sub.add_parser("dry-run", help="Validate engine/backend/stage & estimate cost locally")
    sp_d.add_argument("--engine", default=None)
    sp_d.add_argument("--task-type", default=None)
    sp_d.add_argument("--backend", default="kaggle_t4")
    sp_d.add_argument("--stage", default="train")
    sp_d.add_argument("--est-seconds", type=int, default=1800)
    sp_d.set_defaults(func=_cmd_dry_run)
    return p


def main(argv: list[str] | None = None) -> int:
    _load_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"[aihub] ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
