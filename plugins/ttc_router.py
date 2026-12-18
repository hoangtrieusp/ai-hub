# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.data_factory import _openai_chat, extract_boxed, generate_with_free_cascade, verify_code, verify_math

_DETACHED_LOCK = threading.Lock()
_DETACHED_THREADS: set[threading.Thread] = set()
MAX_DETACHED_THREADS = max(4, int(os.environ.get("TTC_MAX_DETACHED_THREADS", "32")))
DEFAULT_TOTAL_TIMEOUT_SEC = float(os.environ.get("TTC_TOTAL_TIMEOUT_SEC", "120.0"))


def _prune_detached_threads_locked() -> int:
    dead = [t for t in _DETACHED_THREADS if not t.is_alive()]
    for t in dead:
        _DETACHED_THREADS.discard(t)
    return len(_DETACHED_THREADS)


def get_detached_thread_count() -> int:
    with _DETACHED_LOCK:
        return _prune_detached_threads_locked()


def _check_detached_thread_budget() -> None:
    with _DETACHED_LOCK:
        active = _prune_detached_threads_locked()
        if active >= MAX_DETACHED_THREADS:
            raise RuntimeError(
                f"Detached background thread limit reached ({active}/{MAX_DETACHED_THREADS}); refusing to spawn additional workers"
            )


def _detach_pool_threads(pool: concurrent.futures.ThreadPoolExecutor) -> int:
    detached = 0
    try:
        import concurrent.futures.thread as _cf_thread

        threads = list(getattr(pool, "_threads", ()))
        for t in threads:
            _cf_thread._threads_queues.pop(t, None)
        alive = [t for t in threads if isinstance(t, threading.Thread) and t.is_alive()]
        if alive:
            with _DETACHED_LOCK:
                _prune_detached_threads_locked()
                for t in alive:
                    _DETACHED_THREADS.add(t)
                detached = len(alive)
    except Exception:
        pass
    return detached


def _shutdown_pool_safely(
    pool: concurrent.futures.ThreadPoolExecutor,
    timed_out: bool,
    grace_sec: float = 0.05,
) -> int:
    pool.shutdown(wait=False, cancel_futures=True)
    threads = [t for t in list(getattr(pool, "_threads", ())) if isinstance(t, threading.Thread) and t.is_alive()]
    if threads and grace_sec > 0:
        end_grace = time.monotonic() + grace_sec
        for t in threads:
            rem = end_grace - time.monotonic()
            if rem <= 0:
                break
            t.join(timeout=rem)
    still_alive = [t for t in threads if t.is_alive()]
    if timed_out or still_alive:
        return _detach_pool_threads(pool)
    return 0


def _validate_positive_timeout(val: float, name: str = "total_timeout_sec") -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {val!r}")
    return float(val)


def _call_cascade_with_timeout(prompt: str, total_timeout_sec: float) -> tuple[str, str]:
    timeout = _validate_positive_timeout(total_timeout_sec, "total_timeout_sec")
    _check_detached_thread_budget()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    timed_out = False
    fut = pool.submit(generate_with_free_cascade, prompt)
    try:
        return fut.result(timeout=timeout)
    except concurrent.futures.TimeoutError as exc:
        timed_out = True
        fut.cancel()
        raise TimeoutError(f"Provider cascade exceeded total_timeout_sec={timeout:.2f}s") from exc
    finally:
        _shutdown_pool_safely(pool, timed_out=timed_out)


def s1_budget_forcing(
    prompt: str,
    generate_fn: Callable[[str], str],
    wait_rounds: int = 2,
    max_draft_chars: int = 2500,
    total_timeout_sec: float | None = None,
) -> str:
    deadline = (
        time.monotonic() + _validate_positive_timeout(total_timeout_sec, "total_timeout_sec")
        if total_timeout_sec is not None
        else None
    )
    trace = generate_fn(prompt)
    for _ in range(wait_rounds):
        if deadline is not None and time.monotonic() >= deadline:
            break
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
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
    total_timeout_sec: float | None = None,
) -> str:
    eff_timeout = _validate_positive_timeout(timeout_s, "timeout_s")
    if total_timeout_sec is not None:
        eff_timeout = min(eff_timeout, _validate_positive_timeout(total_timeout_sec, "total_timeout_sec"))
    owns_pool = executor is None
    if owns_pool:
        _check_detached_thread_budget()
    pool = executor if executor is not None else concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_parallel))
    futures = [pool.submit(generate_fn, prompt) for _ in range(max(1, n_parallel))]
    fallback = ""
    timed_out = False
    try:
        for fut in concurrent.futures.as_completed(futures, timeout=eff_timeout):
            try:
                ans = fut.result()
                if not isinstance(ans, str) or not ans.strip():
                    continue
                if not fallback:
                    fallback = ans
                if verifier_fn is None or verifier_fn(ans):
                    return ans
            except Exception as exc:
                print(f"[first_finish_search] Worker error: {str(exc)[:120]}", file=sys.stderr)
                continue
    except concurrent.futures.TimeoutError:
        timed_out = True
    finally:
        for f in futures:
            f.cancel()
        if owns_pool:
            _shutdown_pool_safely(pool, timed_out=timed_out)
    if not fallback:
        raise RuntimeError("All first_finish_search workers failed, timed out, or returned empty output")
    return fallback


def _clip_draft(text: str, limit: int = 2500) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= 10:
        return text[:limit]
    half = limit // 2 - 4
    return text[:half] + "\n...\n" + text[-half:]


def _s1_parallel_solve(
    prompt: str,
    task_type: str = "math",
    k_samples: int = 1,
    timeout_s: float = 90.0,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
    total_timeout_sec: float | None = None,
) -> str:
    eff_timeout = _validate_positive_timeout(
        total_timeout_sec if total_timeout_sec is not None else timeout_s,
        "total_timeout_sec",
    )
    deadline = time.monotonic() + eff_timeout

    def _bounded_gen(q: str) -> str:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"s1 solve exceeded total_timeout_sec={eff_timeout:.2f}s")
        return _call_cascade_with_timeout(q, total_timeout_sec=rem)[0]

    if k_samples <= 1 or task_type != "math":
        return s1_budget_forcing(prompt, _bounded_gen, total_timeout_sec=max(0.01, deadline - time.monotonic()))
    owns_pool = executor is None
    if owns_pool:
        _check_detached_thread_budget()
    pool = executor if executor is not None else concurrent.futures.ThreadPoolExecutor(max_workers=min(8, k_samples))
    futs = [
        pool.submit(s1_budget_forcing, prompt, _bounded_gen, 2, 2500, max(0.01, deadline - time.monotonic()))
        for _ in range(k_samples)
    ]
    samples: list[str] = []
    timed_out = False
    try:
        for fut in concurrent.futures.as_completed(futs, timeout=max(0.01, deadline - time.monotonic())):
            try:
                ans = fut.result()
                if ans and ans.strip():
                    samples.append(ans)
            except Exception as exc:
                print(f"[_s1_parallel_solve] Worker error: {str(exc)[:120]}", file=sys.stderr)
                continue
    except concurrent.futures.TimeoutError:
        timed_out = True
    finally:
        for f in futs:
            f.cancel()
        if owns_pool:
            _shutdown_pool_safely(pool, timed_out=timed_out)
    if not samples:
        raise RuntimeError("All s1_parallel_solve samples failed or timed out")
    if task_type == "math":
        boxed = [s for s in samples if r"\boxed{" in s and extract_boxed(s)]
        pool_samples = boxed if boxed else samples
        extracted = [extract_boxed(s) for s in pool_samples]
        votes = Counter(a.replace(" ", "").lower() for a in extracted if a)
        if votes:
            top_norm, _ = votes.most_common(1)[0]
            for s, ex in zip(pool_samples, extracted):
                if ex.replace(" ", "").lower() == top_norm:
                    return s
    return samples[0]


def symbolic_moa_solve(
    prompt: str,
    timeout_s: float = 50.0,
    k_samples: int = 1,
    task_type: str = "math",
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
    total_timeout_sec: float | None = None,
) -> dict[str, str]:
    stage_timeout = _validate_positive_timeout(timeout_s, "timeout_s")
    overall_timeout = _validate_positive_timeout(
        total_timeout_sec if total_timeout_sec is not None else max(stage_timeout, DEFAULT_TOTAL_TIMEOUT_SEC),
        "total_timeout_sec",
    )
    deadline = time.monotonic() + overall_timeout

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
        rem_proposer = max(0.05, min(stage_timeout, deadline - time.monotonic()))
        req_timeout = max(0.5, min(45.0, rem_proposer))
        owns_pool = executor is None
        if owns_pool:
            _check_detached_thread_budget()
        pool = executor if executor is not None else concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(tasks)))
        fut_to_prov = {
            pool.submit(_openai_chat, u, k, m, prompt, 1024, 1, req_timeout): prov
            for prov, u, k, m in tasks
        }
        timed_out = False
        try:
            for fut in concurrent.futures.as_completed(fut_to_prov, timeout=rem_proposer):
                try:
                    res = fut.result()
                    if res and res.strip():
                        draft_pairs.append((fut_to_prov[fut], res))
                except Exception as exc:
                    print(f"[symbolic_moa_solve] Proposer {fut_to_prov[fut]} error: {str(exc)[:120]}", file=sys.stderr)
                    continue
        except concurrent.futures.TimeoutError:
            timed_out = True
        finally:
            for f in fut_to_prov:
                f.cancel()
            if owns_pool:
                _shutdown_pool_safely(pool, timed_out=timed_out)

    drafts = [d for _, d in draft_pairs]
    if not drafts:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"symbolic_moa_solve exceeded total_timeout_sec={overall_timeout:.2f}s before fallback cascade")
        ans, src = _call_cascade_with_timeout(prompt, total_timeout_sec=rem)
        return {"answer": ans, "num_proposers": "0", "aggregator": src}

    if len(drafts) == 1:
        return {"answer": drafts[0], "num_proposers": "1", "aggregator": draft_pairs[0][0]}

    extracted = [(extract_boxed(d) if r"\boxed{" in d else "") for d in drafts] if task_type == "math" else []
    has_boxed = task_type == "math" and any(bool(ex) for ex in extracted)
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
    fallback_ans = drafts[0]
    if votes:
        top_norm, _ = votes.most_common(1)[0]
        for d, ex in zip(drafts, extracted):
            if ex.replace(" ", "").lower() == top_norm:
                fallback_ans = d
                break
    rem_agg = deadline - time.monotonic()
    if rem_agg <= 0:
        print("[symbolic_moa_solve] Overall timeout exhausted before aggregation; falling back to best draft", file=sys.stderr)
        return {"answer": fallback_ans, "num_proposers": str(len(drafts)), "aggregator": "fallback_draft"}
    try:
        final_ans, agg_src = _call_cascade_with_timeout(agg_prompt, total_timeout_sec=rem_agg)
        if not isinstance(final_ans, str) or not final_ans.strip():
            raise ValueError("Aggregator returned empty response")
        return {"answer": final_ans, "num_proposers": str(len(drafts)), "aggregator": agg_src}
    except Exception as exc:
        print(f"[symbolic_moa_solve] Aggregator failed ({str(exc)[:120]}); falling back to best draft", file=sys.stderr)
        return {"answer": fallback_ans, "num_proposers": str(len(drafts)), "aggregator": "fallback_draft"}


def eval_benchmark(
    input_jsonl: Path,
    mode: str = "moa",
    k_samples: int = 1,
    total_timeout_sec: float | None = None,
) -> dict[str, Any]:
    if mode not in ("moa", "s1"):
        raise ValueError(f"Unsupported eval mode: {mode!r} (expected 'moa' or 's1')")
    row_timeout = (
        _validate_positive_timeout(total_timeout_sec, "total_timeout_sec")
        if total_timeout_sec is not None
        else DEFAULT_TOTAL_TIMEOUT_SEC
    )
    raw_lines = [ln for ln in input_jsonl.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not raw_lines:
        raise ValueError(f"Input JSONL is empty: {input_jsonl}")
    rows: list[Any] = []
    errors = 0
    for lineno, ln in enumerate(raw_lines, start=1):
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError as exc:
            errors += 1
            print(f"[eval_benchmark] Skipping invalid JSON on line {lineno}: {str(exc)[:120]}", file=sys.stderr)
    passed = 0
    latencies: list[float] = []
    _check_detached_thread_budget()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, k_samples * 2)))
    try:
        for row in rows:
            t0 = time.monotonic()
            try:
                if not isinstance(row, dict):
                    raise ValueError("Eval row must be a JSON object")
                prompt = row.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("Eval row missing valid string 'prompt'")
                raw_task = row.get("task", "math")
                if not isinstance(raw_task, str) or not raw_task.strip():
                    raise ValueError(f"Invalid eval task: {raw_task!r}")
                task_type = raw_task.strip().lower()
                if task_type not in ("math", "code"):
                    raise ValueError(f"Unsupported eval task: {task_type}")
                if task_type == "code":
                    test_code = row.get("test_code")
                    if not isinstance(test_code, str) or not test_code.strip():
                        raise ValueError("Code eval row missing valid string 'test_code'")
                else:
                    gold = row.get("gold")
                    if gold is None or isinstance(gold, bool) or not str(gold).strip():
                        raise ValueError("Math eval row missing valid 'gold'")
                if mode == "s1":
                    ans = _s1_parallel_solve(
                        prompt,
                        task_type=task_type,
                        k_samples=k_samples,
                        executor=pool,
                        total_timeout_sec=row_timeout,
                    )
                else:
                    ans = symbolic_moa_solve(
                        prompt,
                        k_samples=k_samples,
                        task_type=task_type,
                        executor=pool,
                        total_timeout_sec=row_timeout,
                    )["answer"]
                if task_type == "code":
                    ok = verify_code(ans, row["test_code"])
                else:
                    ok = verify_math(ans, str(row["gold"]))
                if ok:
                    passed += 1
            except Exception as exc:
                errors += 1
                print(f"[eval_benchmark] Error evaluating row: {exc}", file=sys.stderr, flush=True)
            latencies.append(time.monotonic() - t0)
    finally:
        _shutdown_pool_safely(pool, timed_out=False)
    total_items = len(raw_lines)
    total = max(1, total_items)
    return {
        "total": total_items,
        "passed": passed,
        "errors": errors,
        "eval_score": round(passed / total, 4),
        "avg_latency_s": round(sum(latencies) / max(1, len(latencies)), 3),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Test-Time Compute & Symbolic MoA CLI")
    parser.add_argument("--mode", choices=["moa", "s1", "eval"], default="moa")
    parser.add_argument("--eval-mode", choices=["moa", "s1"], default="moa")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--total-timeout-sec", type=float, default=DEFAULT_TOTAL_TIMEOUT_SEC)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be >= 1")
    if not math.isfinite(args.total_timeout_sec) or args.total_timeout_sec <= 0:
        parser.error("--total-timeout-sec must be > 0")
    if args.mode == "eval":
        if not args.input_jsonl:
            raise SystemExit("--input-jsonl required for --mode eval")
        result = eval_benchmark(
            args.input_jsonl,
            mode=args.eval_mode,
            k_samples=args.k,
            total_timeout_sec=args.total_timeout_sec,
        )
        payload = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=args.output_json.parent, prefix=f".{args.output_json.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                    tmp_f.write(payload)
                    tmp_f.flush()
                    try:
                        os.fsync(tmp_f.fileno())
                    except OSError:
                        pass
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
        if result["total"] == 0 or result["errors"] > 0:
            sys.exit(1)
    elif args.mode == "s1":
        if not args.prompt.strip():
            raise SystemExit("--prompt required for --mode s1")
        print(_s1_parallel_solve(args.prompt, task_type="math", k_samples=args.k, total_timeout_sec=args.total_timeout_sec))
    else:
        if not args.prompt.strip():
            raise SystemExit("--prompt required for --mode moa")
        print(
            json.dumps(
                symbolic_moa_solve(args.prompt, k_samples=args.k, total_timeout_sec=args.total_timeout_sec),
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
