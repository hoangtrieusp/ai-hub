# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Standalone reusable Evaluation & Benchmark Harness for ai-hub.

Supports:
- pass@k and pass^k (consistency across k trials)
- Domain metrics: WER/CER (audio), macro-F1/accuracy (vision/tabular), MAE/RMSE/MASE (timeseries)
- Math/exact boxed answer grading via `engines.data_factory.extract_boxed`
- Champion-vs-candidate promotion gate with configurable minimum delta
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from engines.data_factory import extract_boxed


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive integers")
    if c < 0 or c > n:
        raise ValueError("c must satisfy 0 <= c <= n")
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def compute_pass_pow_k(n: int, c: int, k: int) -> float:
    """Reliability metric pass^k = (c / n)^k (all k independent trials pass)."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive integers")
    if c < 0 or c > n:
        raise ValueError("c must satisfy 0 <= c <= n")
    return (c / n) ** k


def _levenshtein(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, 1):
        curr = [i]
        for j, item_b in enumerate(seq_b, 1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(references: Sequence[str], hypotheses: Sequence[str]) -> dict[str, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER)."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty sequences of equal length")
    word_edits = 0
    word_total = 0
    char_edits = 0
    char_total = 0
    for ref, hyp in zip(references, hypotheses):
        r_words = ref.strip().split()
        h_words = hyp.strip().split()
        word_edits += _levenshtein(r_words, h_words)
        word_total += max(1, len(r_words))
        r_chars = list(ref.strip())
        h_chars = list(hyp.strip())
        char_edits += _levenshtein(r_chars, h_chars)
        char_total += max(1, len(r_chars))
    return {
        "wer": round(word_edits / word_total, 6),
        "cer": round(char_edits / char_total, 6),
    }


def compute_classification_metrics(y_true: Sequence[Any], y_pred: Sequence[Any]) -> dict[str, float]:
    """Compute accuracy and macro-F1 without external ML dependencies."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")
    labels = sorted(set(y_true) | set(y_pred), key=str)
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lbl and b != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return {
        "accuracy": round(correct / len(y_true), 6),
        "macro_f1": round(sum(f1s) / len(f1s), 6),
    }


def compute_timeseries_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    insample_naive_scale: float | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, and optional MASE on finite forecast pairs."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")
    pairs = [(float(a), float(b)) for a, b in zip(y_true, y_pred) if math.isfinite(a) and math.isfinite(b)]
    if not pairs:
        raise ValueError("No finite forecast pairs")
    mae = sum(abs(a - b) for a, b in pairs) / len(pairs)
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs))
    out = {"mae": round(mae, 6), "rmse": round(rmse, 6)}
    if insample_naive_scale is not None and insample_naive_scale > 0:
        out["mase"] = round(mae / insample_naive_scale, 6)
    return out


def grade_boxed_predictions(records: Sequence[dict[str, Any]], k: int = 1) -> dict[str, Any]:
    """Grade JSONL records of `{target, predictions: [...]}` with pass@k and pass^k."""
    if not records:
        raise ValueError("records must be non-empty")
    pass_at_k_vals: list[float] = []
    pass_pow_k_vals: list[float] = []
    for rec in records:
        target = str(rec.get("target") or "").strip().lower()
        preds = rec.get("predictions")
        if not isinstance(preds, list) or not preds:
            preds = [str(rec.get("prediction") or "")]
        c = 0
        for p in preds:
            extracted = extract_boxed(str(p))
            cand = (extracted if extracted is not None else str(p)).strip().lower()
            if target and cand == target:
                c += 1
        pass_at_k_vals.append(compute_pass_at_k(len(preds), c, k))
        pass_pow_k_vals.append(compute_pass_pow_k(len(preds), c, k))
    n = len(records)
    return {
        "num_samples": n,
        f"pass_at_{k}": round(sum(pass_at_k_vals) / n, 6),
        f"pass_pow_{k}": round(sum(pass_pow_k_vals) / n, 6),
    }


def compare_candidate_vs_champion(
    candidate_score: float,
    champion_score: float,
    *,
    higher_is_better: bool = True,
    min_delta: float = 0.0,
) -> dict[str, Any]:
    """Decide whether a candidate checkpoint beats the current champion."""
    if not (math.isfinite(candidate_score) and math.isfinite(champion_score)):
        raise ValueError("Scores must be finite numbers")
    delta = (candidate_score - champion_score) if higher_is_better else (champion_score - candidate_score)
    promote = delta > min_delta
    return {
        "promote": promote,
        "candidate_score": candidate_score,
        "champion_score": champion_score,
        "improvement": round(delta, 6),
        "min_delta": min_delta,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ai-hub standalone evaluation harness")
    p.add_argument("--input", required=True, help="Path to JSONL predictions file")
    p.add_argument("--k", type=int, default=1, help="k for pass@k and pass^k")
    p.add_argument("--champion-score", type=float, default=None, help="Optional baseline score for promotion gate")
    p.add_argument("--min-delta", type=float, default=0.0)
    args = p.parse_args(argv)

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    res = grade_boxed_predictions(rows, k=args.k)
    if args.champion_score is not None:
        res["promotion_gate"] = compare_candidate_vs_champion(
            res[f"pass_at_{args.k}"], args.champion_score, min_delta=args.min_delta
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
