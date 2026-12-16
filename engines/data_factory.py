from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _openai_chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int = 1024, max_retries: int = 3) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "AI-Hub-DataFactory/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as he:
            last_exc = he
            if he.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                ra = he.headers.get("Retry-After") if he.headers else None
                delay = float(ra) if ra and ra.isdigit() else (2 ** attempt) + random.uniform(0.1, 0.8)
                time.sleep(min(delay, 30.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as ue:
            last_exc = ue
            if attempt + 1 < max_retries:
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise
    raise RuntimeError(f"OpenAI chat failed: {last_exc}")


def generate_with_free_cascade(prompt: str) -> tuple[str, str]:
    providers = []
    if os.environ.get("GROQ_API_KEY"):
        providers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], "openai/gpt-oss-20b"))
    if os.environ.get("OPENROUTER_API_KEY"):
        providers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], "qwen/qwen3-32b:free"))
    providers.append(("local_4060", os.environ.get("LOCAL_OPENAI_URL", "http://127.0.0.1:8000/v1"), "local", os.environ.get("LOCAL_MODEL_ID", "local-8b")))

    last_err = ""
    for name, url, key, model in providers:
        try:
            text = _openai_chat(url, key, model, prompt)
            return text, name
        except Exception as exc:
            last_err = f"{name}: {exc}"
            continue
    raise RuntimeError(f"All free synthesis providers failed: {last_err}")


def extract_boxed(text: str) -> str:
    if not text or not text.strip():
        return ""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx != -1:
        i = idx + len(marker)
        depth = 1
        out: list[str] = []
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "\\" and i + 1 < len(text) and text[i + 1] in "{}":
                out.append(text[i : i + 2])
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(out).strip()
            out.append(ch)
            i += 1
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def verify_math(prediction: str, gold: str) -> bool:
    pred_ans = extract_boxed(prediction)
    try:
        from math_verify import parse, verify
        return bool(verify(parse(gold), parse(pred_ans)))
    except ImportError:
        return pred_ans.replace(" ", "").lower() == gold.replace(" ", "").lower()


def verify_code(solution_code: str, test_code: str, timeout_s: int = 5) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "solution.py").write_text(solution_code, encoding="utf-8")
        (p / "test_solution.py").write_text(test_code, encoding="utf-8")
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": tmp,
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": tmp,
            "TEMP": tmp,
            "TMP": tmp,
        }
        for os_key in ("SYSTEMROOT", "WINDIR", "USERPROFILE", "LOCALAPPDATA"):
            if os_key in os.environ:
                safe_env[os_key] = os.environ[os_key]
        try:
            res = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--noconftest", "--rootdir", tmp, str(p / "test_solution.py")],
                cwd=tmp,
                env=safe_env,
                capture_output=True,
                timeout=timeout_s,
            )
            return res.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False


def deduplicate_prompts(items: list[dict[str, Any]], jaccard_thresh: float = 0.85) -> list[dict[str, Any]]:
    seen_sha: set[str] = set()
    shingles_list: list[set[str]] = []
    kept: list[dict[str, Any]] = []

    for item in items:
        norm = re.sub(r"\s+", " ", item["prompt"].strip().lower())
        if not norm:
            continue
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in seen_sha:
            continue
        words = norm.split()
        shingles = {" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))}
        is_dup = False
        for prev in shingles_list:
            inter = len(shingles & prev)
            union = max(1, len(shingles | prev))
            if inter / union >= jaccard_thresh:
                is_dup = True
                break
        if not is_dup:
            seen_sha.add(h)
            shingles_list.append(shingles)
            kept.append(item)
    return kept


def _curate_one(item: dict[str, Any], rollouts_per_item: int) -> dict[str, Any] | None:
    passed_traces: list[str] = []
    for _ in range(rollouts_per_item):
        trace, _provider = generate_with_free_cascade(item["prompt"])
        ok = verify_math(trace, item["gold"]) if item.get("task", "math") == "math" else verify_code(trace, item.get("test_code", ""))
        if ok:
            passed_traces.append(trace)
    pass_rate = len(passed_traces) / max(1, rollouts_per_item)
    keep = pass_rate > 0.0 if rollouts_per_item <= 1 else (0.0 < pass_rate < 1.0)
    if keep:
        best_trace = max(passed_traces, key=len)
        return {
            "prompt": item["prompt"],
            "gold": item["gold"],
            "pass_rate": round(pass_rate, 3),
            "text": f"User: {item['prompt']}\nAssistant: {best_trace}",
        }
    return None


def curate_s1k_batch(
    raw_items: list[dict[str, Any]],
    rollouts_per_item: int = 3,
    output_jsonl: Path = Path("curated_s1k.jsonl"),
    max_workers: int = 4,
) -> dict[str, Any]:
    unique_items = deduplicate_prompts(raw_items)
    curated: list[dict[str, Any]] = []

    if max_workers <= 1 or len(unique_items) <= 1:
        for item in unique_items:
            res = _curate_one(item, rollouts_per_item)
            if res is not None:
                curated.append(res)
    else:
        workers = min(max_workers, len(unique_items))
        batch_timeout = min(18000, max(180, math.ceil(len(unique_items) / max(1, workers)) * 180))
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        try:
            futs = [pool.submit(_curate_one, item, rollouts_per_item) for item in unique_items]
            for fut in concurrent.futures.as_completed(futs, timeout=batch_timeout):
                try:
                    res = fut.result()
                    if res is not None:
                        curated.append(res)
                except Exception:
                    continue
        except concurrent.futures.TimeoutError:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    output_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in curated), encoding="utf-8")
    return {"input": len(raw_items), "deduped": len(unique_items), "curated": len(curated), "path": str(output_jsonl)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, default=Path("curated_s1k.jsonl"))
    parser.add_argument("--rollouts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = [json.loads(ln) for ln in args.input_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(json.dumps(curate_s1k_batch(items, rollouts_per_item=args.rollouts, output_jsonl=args.output_jsonl, max_workers=args.workers), ensure_ascii=False))
