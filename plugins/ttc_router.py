"""
Test-Time Compute (s1 Budget Forcing + First Finish Search) & Zero-Cost MoA Router Plugin
Lets 1.5B-8B local models + Groq Free + OpenRouter :free beat single giant models at $0.
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.data_factory import _openai_chat, generate_with_free_cascade


def s1_budget_forcing(
    prompt: str,
    generate_fn: Callable[[str], str],
    wait_rounds: int = 2,
) -> str:
    """
    Implements s1-style budget forcing (arXiv:2501.19393):
    Appends 'Wait, let me double-check every step.' to extend test-time reasoning depth.
    """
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
) -> str:
    """
    First Finish Search (arXiv:2505.18149):
    Launches n_parallel reasoning rollouts and returns the first verified/completed trace
    (cuts test-time tokens by up to 45% vs Majority Voting).
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = [pool.submit(generate_fn, prompt) for _ in range(n_parallel)]
        fallback = ""
        for fut in concurrent.futures.as_completed(futures):
            try:
                ans = fut.result()
                fallback = fallback or ans
                if verifier_fn is None or verifier_fn(ans):
                    for f in futures:
                        f.cancel()
                    return ans
            except Exception:
                continue
        return fallback


def symbolic_moa_solve(prompt: str) -> dict[str, str]:
    """
    Zero-Cost Symbolic-MoE / MoA Cascade:
    1. Runs parallel cheap proposers (Groq Free + OpenRouter :free / Local 4060).
    2. Aggregates into one synthesized answer.
    """
    proposers: list[tuple[str, str, str, str]] = []
    if os.environ.get("GROQ_API_KEY"):
        proposers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], "openai/gpt-oss-20b"))
    if os.environ.get("OPENROUTER_API_KEY"):
        proposers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], "qwen/qwen3-32b:free"))

    drafts: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(proposers))) as pool:
        futs = [pool.submit(_openai_chat, u, k, m, prompt) for _, u, k, m in proposers]
        for fut in concurrent.futures.as_completed(futs):
            try:
                drafts.append(fut.result())
            except Exception:
                pass

    if not drafts:
        ans, src = generate_with_free_cascade(prompt)
        return {"answer": ans, "aggregator": src}

    agg_prompt = (
        f"Original Question:\n{prompt}\n\n"
        "Below are independent candidate solutions from multiple experts. "
        "Critically verify each step, resolve disagreements, and produce one concise, accurate final answer:\n\n"
        + "\n---\n".join(f"Expert {i + 1}:\n{d}" for i, d in enumerate(drafts))
    )
    final_ans, agg_src = generate_with_free_cascade(agg_prompt)
    return {"answer": final_ans, "num_proposers": str(len(drafts)), "aggregator": agg_src}
