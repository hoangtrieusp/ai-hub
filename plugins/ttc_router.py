from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.data_factory import _openai_chat, generate_with_free_cascade, verify_code, verify_math


def s1_budget_forcing(
    prompt: str,
    generate_fn: Callable[[str], str],
    wait_rounds: int = 2,
) -> str:
    trace = generate_fn(prompt)
    for _ in range(wait_rounds):
        follow_up = (
            f"{prompt}\n\nPrevious draft reasoning:\n{trace}\n\n"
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
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel)
    try:
        futures = [pool.submit(generate_fn, prompt) for _ in range(n_parallel)]
        fallback = ""
        for fut in concurrent.futures.as_completed(futures, timeout=timeout_s):
            try:
                ans = fut.result()
                fallback = fallback or ans
                if verifier_fn is None or verifier_fn(ans):
                    return ans
            except Exception:
                continue
        return fallback
    except concurrent.futures.TimeoutError:
        return fallback
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def symbolic_moa_solve(prompt: str, timeout_s: float = 50.0) -> dict[str, str]:
    proposers: list[tuple[str, str, str, str]] = []
    if os.environ.get("GROQ_API_KEY"):
        proposers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], "openai/gpt-oss-20b"))
    if os.environ.get("OPENROUTER_API_KEY"):
        proposers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], "qwen/qwen3-32b:free"))

    drafts: list[str] = []
    if proposers:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(proposers))
        try:
            futs = [pool.submit(_openai_chat, u, k, m, prompt) for _, u, k, m in proposers]
            for fut in concurrent.futures.as_completed(futs, timeout=timeout_s):
                try:
                    drafts.append(fut.result())
                except Exception:
                    pass
        except concurrent.futures.TimeoutError:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    if not drafts:
        ans, src = generate_with_free_cascade(prompt)
        return {"answer": ans, "num_proposers": "0", "aggregator": src}

    agg_prompt = (
        f"Original Question:\n{prompt}\n\n"
        "Below are independent candidate solutions from multiple experts. "
        "Critically verify each step, resolve disagreements, and produce one concise, accurate final answer:\n\n"
        + "\n---\n".join(f"Expert {i + 1}:\n{d}" for i, d in enumerate(drafts))
    )
    final_ans, agg_src = generate_with_free_cascade(agg_prompt)
    return {"answer": final_ans, "num_proposers": str(len(drafts)), "aggregator": agg_src}


def eval_benchmark(input_jsonl: Path, mode: str = "moa") -> dict[str, Any]:
    rows = [json.loads(ln) for ln in input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    passed = 0
    errors = 0
    latencies: list[float] = []
    for row in rows:
        t0 = time.time()
        try:
            if mode == "s1":
                ans = s1_budget_forcing(row["prompt"], lambda p: generate_with_free_cascade(p)[0])
            else:
                ans = symbolic_moa_solve(row["prompt"])["answer"]
            if row.get("task", "math") == "code":
                ok = verify_code(ans, str(row.get("test_code", "")))
            else:
                ok = verify_math(ans, str(row.get("gold", "")))
            if ok:
                passed += 1
        except Exception:
            errors += 1
        latencies.append(time.time() - t0)
    total = max(1, len(rows))
    return {
        "total": len(rows),
        "passed": passed,
        "errors": errors,
        "eval_score": round(passed / total, 4),
        "avg_latency_s": round(sum(latencies) / total, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test-Time Compute & Symbolic MoA CLI")
    parser.add_argument("--mode", choices=["moa", "s1", "eval"], default="moa")
    parser.add_argument("--eval-mode", choices=["moa", "s1"], default="moa")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    args = parser.parse_args()
    if args.mode == "eval":
        if not args.input_jsonl:
            raise SystemExit("--input-jsonl required for --mode eval")
        print(json.dumps(eval_benchmark(args.input_jsonl, mode=args.eval_mode), indent=2, ensure_ascii=False))
    elif args.mode == "s1":
        print(s1_budget_forcing(args.prompt, lambda p: generate_with_free_cascade(p)[0]))
    else:
        print(json.dumps(symbolic_moa_solve(args.prompt), indent=2, ensure_ascii=False))
