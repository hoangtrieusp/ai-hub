"""
Zero-Cost Data Factory & RLVR Verifier (s1K / LIMO Curation Pipeline)
Routes synthesis across: Groq Free (100 RPD) -> OpenRouter :free (50 RPD) -> Local RTX 4060 OpenAI server.
Grades math via math-verify (symbolic) and code via sandboxed pytest, then filters 0 < pass_rate < 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _openai_chat(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int = 1024) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": max_tokens,
    }).encode("utf-8")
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
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def generate_with_free_cascade(prompt: str) -> tuple[str, str]:
    """Tries Groq Free -> OpenRouter :free -> Local 4060 OpenAI-compatible server."""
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
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return m[-1].strip() if m else text.strip().splitlines()[-1].strip()


def verify_math(prediction: str, gold: str) -> bool:
    pred_ans = extract_boxed(prediction)
    try:
        from math_verify import parse, verify  # type: ignore
        return bool(verify(parse(gold), parse(pred_ans)))
    except ImportError:
        return pred_ans.replace(" ", "").lower() == gold.replace(" ", "").lower()


def verify_code(solution_code: str, test_code: str, timeout_s: int = 5) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "solution.py").write_text(solution_code, encoding="utf-8")
        (p / "test_solution.py").write_text(test_code, encoding="utf-8")
        try:
            res = subprocess.run(["pytest", "-q", str(p / "test_solution.py")], cwd=tmp, capture_output=True, timeout=timeout_s)
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def deduplicate_prompts(items: list[dict[str, Any]], jaccard_thresh: float = 0.85) -> list[dict[str, Any]]:
    seen_sha: set[str] = set()
    shingles_list: list[set[str]] = []
    kept: list[dict[str, Any]] = []

    for item in items:
        norm = re.sub(r"\s+", " ", item["prompt"].strip().lower())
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


def curate_s1k_batch(raw_items: list[dict[str, Any]], rollouts_per_item: int = 3, output_jsonl: Path = Path("curated_s1k.jsonl")) -> dict[str, Any]:
    """s1K / LIMO filter: keep only verifiable items with 0 < pass_rate < 1 (goldilocks difficulty)."""
    unique_items = deduplicate_prompts(raw_items)
    curated: list[dict[str, Any]] = []

    for item in unique_items:
        passed_traces: list[str] = []
        for _ in range(rollouts_per_item):
            trace, provider = generate_with_free_cascade(item["prompt"])
            ok = verify_math(trace, item["gold"]) if item.get("task", "math") == "math" else verify_code(trace, item.get("test_code", ""))
            if ok:
                passed_traces.append(trace)
        pass_rate = len(passed_traces) / rollouts_per_item
        if 0.0 < pass_rate < 1.0:
            # Keep longest verified reasoning trace (LIMO/s1K heuristic)
            best_trace = max(passed_traces, key=len)
            curated.append({
                "prompt": item["prompt"],
                "gold": item["gold"],
                "pass_rate": round(pass_rate, 3),
                "text": f"User: {item['prompt']}\nAssistant: {best_trace}",
            })

    output_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in curated), encoding="utf-8")
    return {"input": len(raw_items), "deduped": len(unique_items), "curated": len(curated), "path": str(output_jsonl)}
