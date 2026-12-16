"""
Autonomous HPO & μP Transfer Controller (Overnight RTX 4060 Proxy -> Kaggle TPU / Modal L4)
Uses Cloudflare D1 as state store and ACE memory to avoid repeating OOM/NaN configs.
"""

from __future__ import annotations

import json
import math
import os
import random
import urllib.request
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _hub_req(path: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = os.environ["AI_HUB_URL"].rstrip("/") + path
    headers = {
        "Authorization": f"Bearer {os.environ['AI_HUB_ADMIN_TOKEN']}",
        "Content-Type": "application/json",
        "User-Agent": "AI-Hub-AutoResearch/2.0",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def mup_transfer_config(proxy_config: dict[str, Any], base_width: int, target_width: int, target_model_id: str) -> dict[str, Any]:
    """Applies Maximal Update Parametrization (μP) LR width scaling from proxy model to target model."""
    width_mult = target_width / max(1, base_width)
    promoted = dict(proxy_config)
    promoted["model_id"] = target_model_id
    promoted["mup_base_width"] = base_width
    promoted["mup_target_width"] = target_width
    promoted["mup_width_mult"] = round(width_mult, 4)
    promoted["lr"] = round(float(proxy_config.get("lr", 2e-4)) / width_mult, 8)
    return promoted


def mutate_hyperparams(base_config: dict[str, Any], ace_lessons: list[dict[str, Any]], seed: int | None = None) -> dict[str, Any]:
    """Generates a log-perturbed HPO candidate while filtering known OOM/NaN signatures."""
    rng = random.Random(seed)
    bad_sigs = {l.get("config_signature", "") for l in ace_lessons if l.get("outcome") in ("oom", "nan_spike")}

    for _ in range(20):
        cand = dict(base_config)
        lr_factor = math.exp(rng.uniform(-0.35, 0.35))
        cand["lr"] = round(float(base_config.get("lr", 2e-4)) * lr_factor, 7)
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
    num_trials: int = 4,
    proxy_steps: int = 200,
) -> list[str]:
    """Enqueues N overnight proxy_search trials on local_4060."""
    status = _hub_req("/status")
    ace = status.get("ace_memory", [])
    created_ids: list[str] = []

    for i in range(num_trials):
        cfg = mutate_hyperparams(base_config, ace, seed=100 + i)
        jid = f"{study_id}-t{i + 1}"
        _hub_req(
            "/jobs",
            method="POST",
            payload={
                "job_id": jid,
                "study_id": study_id,
                "project": project,
                "stage": "proxy_search",
                "priority": 60 - i,
                "target_backend": "local_4060",
                "fallback_backend": "kaggle_t4",
                "config": cfg,
                "max_steps": proxy_steps,
            },
        )
        created_ids.append(jid)
    return created_ids


def promote_best_trial_to_cloud(
    project: str,
    study_id: str,
    best_proxy_config: dict[str, Any],
    base_width: int,
    target_width: int,
    target_model_id: str,
    target_backend: str = "kaggle_tpu",
    fallback_backend: str = "modal_l4",
    max_steps: int = 2000,
) -> dict[str, Any]:
    """Promotes winning proxy trial to Kaggle TPU / Modal L4 via μP scaling."""
    scaled = mup_transfer_config(best_proxy_config, base_width, target_width, target_model_id)
    jid = f"{study_id}-promoted"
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
            "config": scaled,
            "max_steps": max_steps,
        },
    )
