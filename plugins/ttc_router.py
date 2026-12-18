# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.data_factory import _openai_chat, extract_boxed, generate_with_free_cascade, verify_code, verify_math


def s1_budget_forcing(
    prompt: str,
    generate_fn: Callable[[str], str],
    wait_rounds: int = 2,
    max_draft_chars: int = 2500,
) -> str:
    trace = generate_fn(prompt)
    for _ in range(wait_rounds):
        clipped = _clip_draft(trace, max_draft_chars)
        follow_up = (
            f"{prompt}\n\nPrevious draft reasoning:\n{clipped}\n\n"
            "Wait, let me double-check every step for arithmetic, logic, or edge-case errors and give the final verified answer."
        )
        trace = generate_fn(follow_up)
    return trace


def first_finish_search(
    prompt: str,
    generate_fn: Callable[[str], str],
    verifier_fn: Callable[[str], bool] | None = None,
    n_parallel: int = 4,
    timeout_s: float = 60.0,
) -> str:
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_parallel))
    futures = [pool.submit(generate_fn, prompt) for _ in range(max(1, n_parallel))]
    fallback = ""
    try:
        for fut in concurrent.futures.as_completed(futures, timeout=timeout_s):
            try:
                ans = fut.result()
                fallback = fallback or ans
                if verifier_fn is None or verifier_fn(ans):
                    return ans
            except Exception as exc:
                print(f"[first_finish_search] Worker error: {str(exc)[:120]}", file=sys.stderr)
                continue
        return fallback
    except concurrent.futures.TimeoutError:
        return fallback
    finally:
        for f in futures:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)


def _clip_draft(text: str, limit: int = 2500) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 10:
        return text[:limit]
    half = limit // 2 - 4
    return text[:half] + "\n...\n" + text[-half:]


def _s1_parallel_solve(prompt: str, task_type: str = "math", k_samples: int = 1, timeout_s: float = 90.0) -> str:
    if k_samples <= 1 or task_type != "math":
        return s1_budget_forcing(prompt, lambda q: generate_with_free_cascade(q)[0])
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, k_samples))
    futs = [pool.submit(s1_budget_forcing, prompt, lambda q: generate_with_free_cascade(q)[0]) for _ in range(k_samples)]
    samples: list[str] = []
    try:
        for fut in concurrent.futures.as_completed(futs, timeout=timeout_s):
            try:
                ans = fut.result()
                if ans and ans.strip():
                    samples.append(ans)
            except Exception as exc:
                print(f"[_s1_parallel_solve] Worker error: {str(exc)[:120]}", file=sys.stderr)
                continue
    except concurrent.futures.TimeoutError:
        pass
    finally:
        for f in futs:
            f.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    if not samples:
        raise RuntimeError("All s1_parallel_solve samples failed or timed out")
    if task_type == "math":
        boxed = [s for s in samples if r"\boxed{" in s]
        pool_samples = boxed if boxed else samples
        extracted = [extract_boxed(s) for s in pool_samples]
        votes = Counter(a.replace(" ", "").lower() for a in extracted if a)
        if votes:
            top_norm, _ = votes.most_common(1)[0]
            for s, ex in zip(pool_samples, extracted):
                if ex.replace(" ", "").lower() == top_norm:
                    return s
    return samples[0]


def symbolic_moa_solve(prompt: str, timeout_s: float = 50.0, k_samples: int = 1, task_type: str = "math") -> dict[str, str]:
    groq_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    or_model = os.environ.get("OPENROUTER_MODEL", "qwen/qwen3-32b:free")
    proposers: list[tuple[str, str, str, str]] = []
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        proposers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"].strip(), groq_model))
    if (os.environ.get("OPENROUTER_API_KEY") or "").strip():
        proposers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"].strip(), or_model))

    draft_pairs: list[tuple[str, str]] = []
    if proposers:
        tasks = proposers * max(1, k_samples)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tasks)))
        fut_to_prov = {pool.submit(_openai_chat, u, k, m, prompt): prov for prov, u, k, m in tasks}
        try:
            for fut in concurrent.futures.as_completed(fut_to_prov, timeout=timeout_s):
                try:
                    res = fut.result()
                    if res and res.strip():
                        draft_pairs.append((fut_to_prov[fut], res))
                except Exception as exc:
                    print(f"[symbolic_moa_solve] Proposer {fut_to_prov[fut]} error: {str(exc)[:120]}", file=sys.stderr)
                    continue
        except concurrent.futures.TimeoutError:
            pass
        finally:
            for f in fut_to_prov:
                f.cancel()
            pool.shutdown(wait=False, cancel_futures=True)

    drafts = [d for _, d in draft_pairs]
    if not drafts:
        ans, src = generate_with_free_cascade(prompt)
        return {"answer": ans, "num_proposers": "0", "aggregator": src}

    if len(drafts) == 1:
        return {"answer": drafts[0], "num_proposers": "1", "aggregator": draft_pairs[0][0]}

    has_boxed = task_type == "math" and any(r"\boxed{" in d for d in drafts)
    extracted = [(extract_boxed(d) if r"\boxed{" in d else "") for d in drafts] if task_type == "math" else []
    votes = Counter(a.replace(" ", "").lower() for a in extracted if a)
    if task_type == "math" and has_boxed and len(drafts) > 1 and votes:
        top_norm, top_count = votes.most_common(1)[0]
        if top_count * 2 > len(drafts):
            for d, ex in zip(drafts, extracted):
                if ex.replace(" ", "").lower() == top_norm:
                    return {"answer": d, "num_proposers": str(len(drafts)), "aggregator": "majority_vote"}

    vote_summary = ", ".join(f"{ans} ({cnt}x)" for ans, cnt in votes.most_common(5)) if votes else "none"
    by_prov: dict[str, list[str]] = defaultdict(list)
    for prov, d in draft_pairs:
        by_prov[prov].append(d)
    selected_drafts: list[str] = []
    while len(selected_drafts) < 4 and any(by_prov.values()):
        for prov in list(by_prov):
            if by_prov[prov] and len(selected_drafts) < 4:
                selected_drafts.append(by_prov[prov].pop(0))
    tally_section = f"Extracted Answer Vote Tally ({len(drafts)} samples): {vote_summary}\n\n" if task_type == "math" else ""
    agg_prompt = (
        f"Original Question:\n{prompt}\n\n"
        f"{tally_section}"
        "Below are representative candidate solutions. "
        "Critically verify each step, resolve disagreements, and produce one concise, accurate final answer:\n\n"
        + "\n---\n".join(f"Expert {i + 1}:\n{_clip_draft(d, 2500)}" for i, d in enumerate(selected_drafts))
    )
    final_ans, agg_src = generate_with_free_cascade(agg_prompt)
    return {"answer": final_ans, "num_proposers": str(len(drafts)), "aggregator": agg_src}


def eval_benchmark(input_jsonl: Path, mode: str = "moa", k_samples: int = 1) -> dict[str, Any]:
    raw_lines = [ln for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"Input JSONL is empty: {input_jsonl}")
    rows: list[dict[str, Any]] = []
    errors = 0
    for lineno, ln in enumerate(raw_lines, start=1):
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError as exc:
            errors += 1
            print(f"[eval_benchmark] Skipping invalid JSON on line {lineno}: {str(exc)[:120]}", file=sys.stderr)
    passed = 0
    latencies: list[float] = []
    for row in rows:
        t0 = time.monotonic()
        try:
            task_type = str(row.get("task", "math")).strip().lower()
            if task_type not in ("math", "code"):
                raise ValueError(f"Unsupported eval task: {task_type}")
            if mode == "s1":
                ans = _s1_parallel_solve(row["prompt"], task_type=task_type, k_samples=k_samples)
            else:
                ans = symbolic_moa_solve(row["prompt"], k_samples=k_samples, task_type=task_type)["answer"]
            if task_type == "code":
                ok = verify_code(ans, str(row.get("test_code", "")))
            else:
                ok = verify_math(ans, str(row.get("gold", "")))
            if ok:
                passed += 1
        except Exception as exc:
            errors += 1
            print(f"[eval_benchmark] Error evaluating row: {exc}", file=sys.stderr, flush=True)
        latencies.append(time.monotonic() - t0)
    total_items = len(raw_lines)
    total = max(1, total_items)
    return {
        "total": total_items,
        "passed": passed,
        "errors": errors,
        "eval_score": round(passed / total, 4),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test-Time Compute & Symbolic MoA CLI")
    parser.add_argument("--mode", choices=["moa", "s1", "eval"], default="moa")
    parser.add_argument("--eval-mode", choices=["moa", "s1"], default="moa")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be >= 1")
    if args.mode == "eval":
        if not args.input_jsonl:
            raise SystemExit("--input-jsonl required for --mode eval")
        payload = json.dumps(eval_benchmark(args.input_jsonl, mode=args.eval_mode, k_samples=args.k), indent=2, ensure_ascii=False)
        if args.output_json:
            import os
            import tempfile

            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=args.output_json.parent, prefix=f".{args.output_json.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                    tmp_f.write(payload)
                os.replace(tmp_name, args.output_json)
            except BaseException:
                if os.path.exists(tmp_name):
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                raise
        else:
            print(payload)
    elif args.mode == "s1":
        if not args.prompt.strip():
            raise SystemExit("--prompt required for --mode s1")
        print(s1_budget_forcing(args.prompt, lambda p: generate_with_free_cascade(p)[0]))
    else:
        if not args.prompt.strip():
            raise SystemExit("--prompt required for --mode moa")
        print(json.dumps(symbolic_moa_solve(args.prompt, k_samples=args.k), indent=2, ensure_ascii=False))
