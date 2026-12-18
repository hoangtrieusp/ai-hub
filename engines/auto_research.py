# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _hub_req(path: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    raw_base_url = os.environ.get("AI_HUB_URL", "").strip()
    if not raw_base_url:
        raise RuntimeError("Missing required environment variable: AI_HUB_URL")
    base_url = raw_base_url.rstrip("/")
    parsed = urllib.parse.urlparse(base_url)
    is_local = (
        parsed.scheme == "http"
        and parsed.hostname in ("127.0.0.1", "localhost")
        and parsed.username is None
        and parsed.password is None
    )
    if not (parsed.scheme == "https" or is_local):
        raise ValueError(f"AI_HUB_URL must use https:// (got {base_url!r})")
    url = base_url + path
    admin_token = os.environ.get("AI_HUB_ADMIN_TOKEN", "").strip()
    if not admin_token:
        raise RuntimeError("Missing required environment variable: AI_HUB_ADMIN_TOKEN")
    headers = {
        "Authorization": f"Bearer {admin_token}",
        "Content-Type": "application/json",
        "User-Agent": "AI-Hub-AutoResearch/2.0",
    }
    data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
    for attempt in range(3):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            if he.code in (429, 502, 503, 504) and attempt < 2:
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead, json.JSONDecodeError):
            if attempt < 2:
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise
    raise RuntimeError(f"Hub request failed: {method} {path}")


def _bounded_job_id(prefix: str, suffix: str, max_len: int = 64) -> str:
    if len(suffix) >= max_len:
        return suffix[-max_len:]
    head = prefix[: max(1, max_len - len(suffix))].rstrip("-")
    return f"{head}{suffix}"


def choose_optimal_backend(stage: str, model_id: str, quotas: list[dict[str, Any]], cloud_only: bool = False) -> str:
    qmap = {q["backend"]: q for q in quotas}

    def _avail(be: str) -> bool:
        q = qmap.get(be)
        if not q:
            return False
        raw_mc = q.get("max_concurrent")
        max_conc = 1 if raw_mc is None else int(raw_mc)
        if max_conc <= 0 or (q.get("active_sessions") or 0) >= max_conc:
            return False
        monthly_lim = q.get("monthly_limit_cents")
        if monthly_lim is not None:
            pool = q.get("budget_pool")
            pool_cents = sum((v.get("used_cents") or 0) for v in qmap.values() if v.get("budget_pool") == pool) if pool else (q.get("used_cents") or 0)
            if pool_cents >= monthly_lim:
                return False
        weekly_lim = q.get("weekly_limit_sec")
        if weekly_lim is not None and (q.get("used_sec") or 0) >= weekly_lim - 600:
            return False
        monthly_lim_sec = q.get("monthly_limit_sec")
        if monthly_lim_sec is not None and (q.get("used_sec") or 0) >= monthly_lim_sec - 300:
            return False
        return True

    if stage in ("data_prep", "eval"):
        return "gh_actions" if _avail("gh_actions") else ("kaggle_t4" if cloud_only else "local_4060")

    low = model_id.lower()
    is_large = any(tag in low for tag in ("14b", "27b", "32b", "70b", "72b"))
    if is_large:
        for be in ("modal_a100", "modal_l4"):
            if _avail(be):
                return be
        return "modal_l4"

    if stage == "proxy_search":
        candidates = ["kaggle_t4", "modal_l4"] if cloud_only else ["local_4060", "kaggle_t4", "modal_l4"]
    else:
        candidates = ["kaggle_t4", "modal_l4"] if cloud_only else ["kaggle_t4", "local_4060", "modal_l4"]

    for be in candidates:
        if _avail(be):
            return be
    return candidates[0]


def mup_transfer_config(proxy_config: dict[str, Any], base_width: int, target_width: int, target_model_id: str) -> dict[str, Any]:
    if base_width <= 0 or target_width <= 0:
        raise ValueError("base_width and target_width must be positive")
    raw_lr = float(proxy_config.get("lr", 2e-4))
    if not math.isfinite(raw_lr) or raw_lr <= 0:
        raise ValueError(f"proxy_config lr must be finite and > 0 (got {raw_lr!r})")
    width_mult = target_width / base_width
    promoted = dict(proxy_config)
    promoted["model_id"] = target_model_id
    promoted["mup_base_width"] = base_width
    promoted["mup_target_width"] = target_width
    promoted["mup_width_mult"] = round(width_mult, 4)
    if proxy_config.get("mup_lr_prescaled"):
        print(
            "[auto_research] Warning: proxy_config already has mup_lr_prescaled=True; skipping LR rescaling to avoid double-scaling.",
            file=sys.stderr,
            flush=True,
        )
        promoted["lr"] = max(1e-10, round(raw_lr, 10))
    else:
        scaled_lr = raw_lr / width_mult
        promoted["lr"] = 1e-10 if scaled_lr < 1e-10 else round(scaled_lr, 10)
    promoted["mup_lr_prescaled"] = True
    return promoted


def mutate_hyperparams(base_config: dict[str, Any], ace_lessons: list[dict[str, Any]], seed: int | None = None) -> dict[str, Any]:
    raw_lr = float(base_config.get("lr", 2e-4))
    if not math.isfinite(raw_lr) or raw_lr <= 0:
        raise ValueError(f"base_config lr must be finite and > 0 (got {raw_lr!r})")
    rng = random.Random(seed)
    bad_sigs = {l.get("config_signature", "") for l in ace_lessons if l.get("outcome") in ("oom", "nan_spike")}

    for _ in range(20):
        cand = dict(base_config)
        lr_factor = math.exp(rng.uniform(-0.35, 0.35))
        cand["lr"] = max(1e-10, round(raw_lr * lr_factor, 7))
        cand["weight_decay"] = rng.choice([0.0, 0.01, 0.05])
        cand["lora_r"] = rng.choice([8, 16, 32])
        sig = f"bs={cand.get('global_batch_size', 16)},lr={cand['lr']},seq={cand.get('seq_len', 1024)}"
        if sig not in bad_sigs:
            return cand
    return dict(base_config)


def spawn_proxy_sweep(
    project: str,
    study_id: str,
    base_config: dict[str, Any],
    num_trials: int = 3,
    proxy_steps: int = 200,
    backends: list[str] | None = None,
    fallback_backend: str = "kaggle_t4",
    seeds: list[int] | None = None,
    max_trials: int = 20,
    cloud_only: bool = False,
) -> list[dict[str, Any]]:
    status = _hub_req("/status")
    ace = status.get("ace_memory", [])
    quotas = [dict(q) for q in status.get("quotas", [])]
    seed_list = seeds or [42]
    max_configs = max(1, max_trials // max(1, len(seed_list)))
    capped_trials = max(1, min(num_trials, max_configs))
    created: list[dict[str, Any]] = []

    for i in range(capped_trials):
        trial_seed = zlib.crc32(f"{study_id}:{i}".encode("utf-8")) & 0x7FFFFFFF
        mutated = mutate_hyperparams(base_config, ace, seed=trial_seed)
        if backends:
            target_be = backends[i % len(backends)]
        else:
            target_be = choose_optimal_backend("proxy_search", str(base_config.get("model_id", "")), quotas, cloud_only=cloud_only)
            for q in quotas:
                if q.get("backend") == target_be:
                    q["active_sessions"] = (q.get("active_sessions") or 0) + len(seed_list)
                    break
        fb_candidates = [fallback_backend, "modal_l4", "kaggle_t4"] + ([] if cloud_only else ["local_4060"])
        fb_be = next((b for b in fb_candidates if b and b != target_be), None)
        for s in seed_list:
            cfg = dict(mutated)
            cfg["seed"] = s
            jid = _bounded_job_id(study_id, f"-t{i + 1}") if len(seed_list) == 1 else _bounded_job_id(study_id, f"-t{i + 1}-s{s}")
            _hub_req(
                "/jobs",
                method="POST",
                payload={
                    "job_id": jid,
                    "study_id": study_id,
                    "project": project,
                    "stage": "proxy_search",
                    "priority": 60 - i,
                    "target_backend": target_be,
                    "fallback_backend": fb_be,
                    "config": cfg,
                    "max_steps": proxy_steps,
                },
            )
            created.append({"job_id": jid, "seed": s, "target_backend": target_be, "fallback_backend": fb_be})
    return created


def promote_best_trial_to_cloud(
    project: str,
    study_id: str,
    best_proxy_config: dict[str, Any],
    base_width: int,
    target_width: int,
    target_model_id: str,
    target_backend: str = "kaggle_t4",
    fallback_backend: str = "modal_l4",
    max_steps: int = 2000,
) -> dict[str, Any]:
    scaled = mup_transfer_config(best_proxy_config, base_width, target_width, target_model_id)
    jid = _bounded_job_id(study_id, "-promoted")
    try:
        exp = _hub_req(f"/export?{urllib.parse.urlencode({'study_id': study_id, 'format': 'json'})}")
        for ex_row in exp.get("rows", []):
            if ex_row.get("stage") == "train" and ex_row.get("status") not in ("failed", "cancelled", "pruned"):
                return {"status": "already_promoted", "job_id": ex_row.get("job_id", jid), "job": ex_row}
    except Exception as exc:
        print(
            f"[auto_research] Warning: /export idempotency check failed for study {study_id}: {exc}",
            file=sys.stderr,
            flush=True,
        )
    try:
        existing = _hub_req(f"/jobs/{urllib.parse.quote(jid, safe='')}")
        ex_job = existing.get("job")
        if ex_job:
            if ex_job.get("status") not in ("failed", "cancelled", "pruned"):
                return {"status": "already_promoted", "job_id": jid, "job": ex_job}
            jid = _bounded_job_id(study_id, f"-promoted-{int(time.time())}")
    except urllib.error.HTTPError as he:
        if he.code != 404:
            raise
    return _hub_req(
        "/jobs",
        method="POST",
        payload={
            "job_id": jid,
            "study_id": study_id,
            "project": project,
            "stage": "train",
            "priority": 90,
            "target_backend": target_backend,
            "fallback_backend": fallback_backend,
            "promote_study": True,
            "config": scaled,
            "max_steps": max_steps,
        },
    )


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _row_rank_key(x: dict[str, Any]) -> tuple[int, float, float]:
    ev = _finite_float(x.get("eval_score"))
    ls = _finite_float(x.get("best_val_loss"))
    return (0 if ev is not None else 1, -ev if ev is not None else 0.0, ls if ls is not None else float("inf"))


def _trial_rank_key(group: list[dict[str, Any]]) -> tuple[int, int, float, float]:
    evals = [v for v in (_finite_float(x.get("eval_score")) for x in group) if v is not None]
    losses = [v for v in (_finite_float(x.get("best_val_loss")) for x in group) if v is not None]
    has_eval_rank = 0 if evals else 1
    missing_evals = len(group) - len(evals)
    mean_eval = -(sum(evals) / len(evals)) if evals else 0.0
    mean_loss = (sum(losses) / len(losses)) if losses else float("inf")
    return (has_eval_rank, missing_evals, mean_eval, mean_loss)


def auto_promote_from_status(
    project: str,
    study_id: str,
    base_width: int,
    target_width: int,
    target_model_id: str,
    base_lr: float = 2e-4,
    target_backend: str = "kaggle_t4",
    fallback_backend: str = "modal_l4",
    max_steps: int = 2000,
    force: bool = False,
) -> dict[str, Any]:
    exp = _hub_req(f"/export?{urllib.parse.urlencode({'study_id': study_id, 'format': 'json'})}")
    rows = exp.get("rows", [])
    if not rows:
        print(
            f"Warning: /export returned no rows for study {study_id}; falling back to truncated /status recent_jobs",
            file=sys.stderr,
        )
        status = _hub_req("/status")
        rows = status.get("recent_jobs", [])

    study_rows = [
        j for j in rows
        if (
            j.get("study_id") == study_id
            if j.get("study_id")
            else bool(re.match(rf"^{re.escape(study_id)}-t\d+(?:-s\d+)?$", str(j.get("job_id", ""))))
        )
        and j.get("stage") == "proxy_search"
    ]
    in_flight = [j for j in study_rows if j.get("status") in ("queued", "running", "preempted")]
    if in_flight and not force:
        raise RuntimeError(f"Study {study_id} still has {len(in_flight)} in-flight proxy trials; pass --force to promote early")

    completed = [
        j for j in study_rows
        if j.get("status") == "completed"
        and (_finite_float(j.get("best_val_loss")) is not None or _finite_float(j.get("eval_score")) is not None)
    ]
    if not completed:
        raise RuntimeError(f"No completed proxy trials found for {study_id}")

    by_trial: dict[str, list[dict[str, Any]]] = {}
    for j in completed:
        jid = str(j["job_id"])
        trial_key = re.sub(r"-s\d+$", "", jid)
        by_trial.setdefault(trial_key, []).append(j)

    max_group = max(len(g) for g in by_trial.values())
    min_seeds = max(1, (max_group + 1) // 2)
    eligible_groups = [g for g in by_trial.values() if len(g) >= min_seeds] or list(by_trial.values())

    best_group = min(eligible_groups, key=_trial_rank_key)
    best = min(best_group, key=_row_rank_key)
    raw_cfg = best.get("config_json")
    winner_cfg: Any = None
    if isinstance(raw_cfg, dict):
        winner_cfg = dict(raw_cfg)
    elif isinstance(raw_cfg, str) and raw_cfg.strip():
        try:
            winner_cfg = json.loads(raw_cfg)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid config_json for job {best['job_id']}: {exc}") from exc
    else:
        job_detail = _hub_req(f"/jobs/{urllib.parse.quote(str(best['job_id']), safe='')}").get("job") or {}
        det_cfg = job_detail.get("config_json")
        if isinstance(det_cfg, dict):
            winner_cfg = dict(det_cfg)
        elif isinstance(det_cfg, str) and det_cfg.strip():
            try:
                winner_cfg = json.loads(det_cfg)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid config_json for job {best['job_id']}: {exc}") from exc
    if not isinstance(winner_cfg, dict):
        raise RuntimeError(f"Missing config_json for winning job {best['job_id']}")

    winner_cfg["winner_job_id"] = best["job_id"]
    winner_cfg["winner_loss"] = best.get("best_val_loss")
    winner_cfg["winner_eval_score"] = best.get("eval_score")

    return promote_best_trial_to_cloud(
        project=project,
        study_id=study_id,
        best_proxy_config=winner_cfg,
        base_width=base_width,
        target_width=target_width,
        target_model_id=target_model_id,
        target_backend=target_backend,
        fallback_backend=fallback_backend,
        max_steps=max_steps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Hub Multi-Backend Auto-Research CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sweep = sub.add_parser("sweep", help="Spawn parallel proxy trials across multiple backends")
    p_sweep.add_argument("--project", required=True)
    p_sweep.add_argument("--study", required=True)
    p_sweep.add_argument("--model", default="unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit")
    p_sweep.add_argument("--dataset", default="")
    p_sweep.add_argument("--trials", type=int, default=3)
    p_sweep.add_argument("--steps", type=int, default=200)
    p_sweep.add_argument("--lr", type=float, default=2e-4)
    p_sweep.add_argument("--backends", default="")
    p_sweep.add_argument("--seeds", default="42", help="Comma-separated seeds for NCKH reproducibility")
    p_sweep.add_argument("--cloud-only", action="store_true", help="Exclude local_4060 from backend selection")
    p_sweep.add_argument("--fallback-backend", default="kaggle_t4", help="Fallback backend on preemption")

    p_prom = sub.add_parser("promote", help="Auto-pick lowest-loss trial and promote with muP scaling")
    p_prom.add_argument("--project", required=True)
    p_prom.add_argument("--study", required=True)
    p_prom.add_argument("--target-model", required=True)
    p_prom.add_argument("--base-width", type=int, default=1536)
    p_prom.add_argument("--target-width", type=int, default=3584)
    p_prom.add_argument("--target-backend", default="kaggle_t4")
    p_prom.add_argument("--fallback-backend", default="modal_l4")
    p_prom.add_argument("--steps", type=int, default=2000)
    p_prom.add_argument("--force", action="store_true")

    args = parser.parse_args()
    if args.cmd == "sweep":
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("--lr must be finite and > 0")
        cfg: dict[str, Any] = {"model_id": args.model, "lr": args.lr, "seq_len": 1024}
        if args.dataset:
            cfg["dataset_path"] = args.dataset
        be_list = [b.strip() for b in args.backends.split(",") if b.strip()] or None
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        res = spawn_proxy_sweep(
            args.project,
            args.study,
            cfg,
            num_trials=args.trials,
            proxy_steps=args.steps,
            backends=be_list,
            fallback_backend=args.fallback_backend,
            seeds=seed_list,
            cloud_only=args.cloud_only,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "promote":
        res = auto_promote_from_status(
            args.project,
            args.study,
            args.base_width,
            args.target_width,
            args.target_model,
            target_backend=args.target_backend,
            fallback_backend=args.fallback_backend,
            max_steps=args.steps,
            force=args.force,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
