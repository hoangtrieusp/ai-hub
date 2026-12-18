# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Embedding and cross-encoder reranker training engine."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = ("embedding", "reranker")


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def _parse_matryoshka_dims(raw: Any) -> list[int] | None:
    if raw is None or raw == "" or raw == []:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        dims = [int(p) for p in parts]
    elif isinstance(raw, (list, tuple)):
        dims = [int(x) for x in raw]
    else:
        raise ValueError(f"Invalid hyperparams.matryoshka_dims value: {raw!r}")
    if not dims or any(d <= 0 for d in dims):
        raise ValueError("hyperparams.matryoshka_dims must contain positive integers")
    return sorted(set(dims), reverse=True)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for train_embed")
    if not spec.model_id:
        raise ValueError("model_id is required for train_embed")
    hp = spec.hyperparams or {}
    eval_ratio = float(hp.get("eval_ratio", 0.0))
    if not (0.0 <= eval_ratio < 1.0):
        raise ValueError("hyperparams.eval_ratio must be in [0.0, 1.0)")
    _parse_matryoshka_dims(hp.get("matryoshka_dims"))


def _load_rows(dataset_path: str) -> list[dict[str, Any]]:
    raw_text = Path(dataset_path).read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text.startswith("["):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError("JSON dataset must be a list of objects")
        return [dict(item) for item in parsed]
    return [json.loads(line) for line in raw_text.splitlines() if line.strip()]


def _split_train_val(
    rows: list[dict[str, Any]],
    eval_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if eval_ratio <= 0.0 or len(rows) < 2:
        return list(rows), []
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, int(round(len(rows) * eval_ratio)))
    val_count = min(val_count, len(rows) - 1)
    val_idx = set(indices[:val_count])
    train_rows = [row for i, row in enumerate(rows) if i not in val_idx]
    val_rows = [row for i, row in enumerate(rows) if i in val_idx]
    return train_rows, val_rows


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _evaluate_embedding(model: Any, val_rows: list[dict[str, Any]]) -> dict[str, float]:
    if not val_rows:
        return {}
    queries = [str(r["query"]) for r in val_rows]
    positives = [str(r["positive"]) for r in val_rows]
    q_embs = model.encode(queries, convert_to_numpy=True, show_progress_bar=False)
    p_embs = model.encode(positives, convert_to_numpy=True, show_progress_bar=False)

    pos_sims = [_cosine_sim(q.tolist(), p.tolist()) for q, p in zip(q_embs, p_embs)]
    result: dict[str, float] = {
        "eval_pos_cosine_sim": round(sum(pos_sims) / len(pos_sims), 6),
    }

    triplet_rows = [i for i, r in enumerate(val_rows) if r.get("negative")]
    if triplet_rows:
        negatives = [str(val_rows[i]["negative"]) for i in triplet_rows]
        n_embs = model.encode(negatives, convert_to_numpy=True, show_progress_bar=False)
        neg_sims: list[float] = []
        correct = 0
        for idx, n_emb in zip(triplet_rows, n_embs):
            n_sim = _cosine_sim(q_embs[idx].tolist(), n_emb.tolist())
            neg_sims.append(n_sim)
            if pos_sims[idx] > n_sim:
                correct += 1
        avg_neg = sum(neg_sims) / len(neg_sims)
        result["eval_neg_cosine_sim"] = round(avg_neg, 6)
        result["eval_cosine_margin"] = round(result["eval_pos_cosine_sim"] - avg_neg, 6)
        result["eval_triplet_accuracy"] = round(correct / len(triplet_rows), 6)
    elif len(val_rows) >= 2:
        q_lists = [q.tolist() for q in q_embs]
        p_lists = [p.tolist() for p in p_embs]
        hits = 0
        for i, q_vec in enumerate(q_lists):
            best_j = max(range(len(p_lists)), key=lambda j: _cosine_sim(q_vec, p_lists[j]))
            if best_j == i:
                hits += 1
        result["eval_inbatch_accuracy"] = round(hits / len(val_rows), 6)

    return result


def _evaluate_reranker(model: Any, val_rows: list[dict[str, Any]]) -> dict[str, float]:
    if not val_rows:
        return {}
    pairs = [(str(r["query"]), str(r["text"])) for r in val_rows]
    labels = [float(r.get("label", 1.0)) for r in val_rows]
    raw_scores = model.predict(pairs, show_progress_bar=False)
    scores = [float(s) for s in raw_scores]
    correct = sum(1 for s, y in zip(scores, labels) if (s >= 0.5) == (y >= 0.5))
    mse = sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels)
    return {
        "eval_accuracy": round(correct / len(labels), 6),
        "eval_mse": round(mse, 6),
    }


def train(
    spec: EngineSpec | dict[str, Any],
    work_dir: Path | str,
    callbacks: TrainCallbacks | None = None,
) -> TrainResult:
    cfg = _normalize_spec(spec)
    validate_config(cfg)
    cb = callbacks or TrainCallbacks()
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from sentence_transformers import CrossEncoder, InputExample, SentenceTransformer, losses
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise missing_dep_error(exc.name or "sentence-transformers", "embed") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for embedding/reranker training")

    hp = dict(cfg.hyperparams or {})
    epochs = max(1, int(hp.get("epochs", 1)))
    batch_size = max(1, int(hp.get("batch_size", 16)))
    lr = float(hp.get("learning_rate", 2e-5))
    eval_ratio = float(hp.get("eval_ratio", 0.0))
    matryoshka_dims = _parse_matryoshka_dims(hp.get("matryoshka_dims"))

    rows = _load_rows(cfg.dataset_path)
    if not rows:
        raise ValueError("Dataset is empty")

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    train_rows, val_rows = _split_train_val(rows, eval_ratio=eval_ratio, seed=cfg.seed)
    final_dir = out_dir / "final"
    steps_per_epoch = max(1, (len(train_rows) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch

    completed_epochs = 0
    completed_steps = 0
    stopped_early = False
    eval_metrics: dict[str, float] = {}
    num_pairs = 0
    num_triplets = 0

    t0 = time.perf_counter()

    if cfg.task_type == "embedding":
        pair_examples: list[Any] = []
        triplet_examples: list[Any] = []
        for r in train_rows:
            if r.get("negative"):
                triplet_examples.append(
                    InputExample(texts=[str(r["query"]), str(r["positive"]), str(r["negative"])])
                )
            else:
                pair_examples.append(InputExample(texts=[str(r["query"]), str(r["positive"])]))
        num_pairs = len(pair_examples)
        num_triplets = len(triplet_examples)

        model = SentenceTransformer(cfg.model_id)
        base_loss = losses.MultipleNegativesRankingLoss(model)
        loss = (
            losses.MatryoshkaLoss(model, base_loss, matryoshka_dims=matryoshka_dims)
            if matryoshka_dims
            else base_loss
        )

        train_objectives: list[tuple[Any, Any]] = []
        if pair_examples:
            train_objectives.append((DataLoader(pair_examples, shuffle=True, batch_size=batch_size), loss))
        if triplet_examples:
            train_objectives.append((DataLoader(triplet_examples, shuffle=True, batch_size=batch_size), loss))

        for epoch in range(1, epochs + 1):
            if cb.should_stop():
                stopped_early = True
                break
            model.fit(
                train_objectives=train_objectives,
                epochs=1,
                optimizer_params={"lr": lr},
                warmup_steps=int(hp.get("warmup_steps", 0)) if epoch == 1 else 0,
                output_path=str(final_dir) if epoch == epochs else None,
                show_progress_bar=False,
            )
            completed_epochs = epoch
            completed_steps = epoch * steps_per_epoch
            eval_metrics = _evaluate_embedding(model, val_rows) if val_rows else {}
            cb.report_step(
                step=completed_steps,
                total_steps=total_steps,
                metrics={"epoch": epoch, **eval_metrics},
            )
            if cb.should_stop():
                stopped_early = True
                break

        if stopped_early or not final_dir.exists():
            model.save(str(final_dir))
    else:
        examples = [
            InputExample(texts=[str(r["query"]), str(r["text"])], label=float(r.get("label", 1.0)))
            for r in train_rows
        ]
        model = CrossEncoder(cfg.model_id, num_labels=1)
        loader = DataLoader(examples, shuffle=True, batch_size=batch_size)

        for epoch in range(1, epochs + 1):
            if cb.should_stop():
                stopped_early = True
                break
            model.fit(
                train_dataloader=loader,
                epochs=1,
                optimizer_params={"lr": lr},
                warmup_steps=int(hp.get("warmup_steps", 0)) if epoch == 1 else 0,
                output_path=str(final_dir) if epoch == epochs else None,
                show_progress_bar=False,
            )
            completed_epochs = epoch
            completed_steps = epoch * steps_per_epoch
            eval_metrics = _evaluate_reranker(model, val_rows) if val_rows else {}
            cb.report_step(
                step=completed_steps,
                total_steps=total_steps,
                metrics={"epoch": epoch, **eval_metrics},
            )
            if cb.should_stop():
                stopped_early = True
                break

        if stopped_early or not final_dir.exists():
            model.save(str(final_dir))

    elapsed_sec = max(1e-6, time.perf_counter() - t0)
    samples_processed = completed_epochs * len(train_rows)
    samples_per_sec = samples_processed / elapsed_sec
    steps_per_sec = completed_steps / elapsed_sec

    cb.save_checkpoint(final_dir, completed_steps, {"task_type": cfg.task_type})
    metrics: dict[str, Any] = {
        "task_type": cfg.task_type,
        "num_rows": len(rows),
        "num_train_rows": len(train_rows),
        "num_val_rows": len(val_rows),
        "num_pairs": num_pairs,
        "num_triplets": num_triplets,
        "matryoshka_dims": matryoshka_dims,
        "epochs": epochs,
        "completed_epochs": completed_epochs,
        "final_step": completed_steps,
        "elapsed_sec": round(elapsed_sec, 4),
        "samples_per_sec": round(samples_per_sec, 4),
        "steps_per_sec": round(steps_per_sec, 4),
        **eval_metrics,
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.log_metrics(metrics)

    status = "preempted" if stopped_early else "completed"
    return TrainResult(
        status=status,
        final_step=completed_steps,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=round(samples_per_sec, 4),
        throughput_unit="samples/sec",
    )
