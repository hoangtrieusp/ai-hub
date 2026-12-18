# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import http.client
import importlib.util
import json
import math
import os
import random
import re
import signal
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

_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "decimal", "fractions", "random", "statistics",
    "itertools", "functools", "operator", "collections", "heapq",
    "bisect", "array", "copy", "re", "string", "typing", "dataclasses",
    "enum", "json", "datetime", "time", "numbers", "abc",  "solution",
})
_FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "breakpoint", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "memoryview", "type", "object", "super",
})
_FORBIDDEN_ATTRS = frozenset({
    "f_globals", "f_builtins", "f_locals", "f_back",
    "gi_frame", "cr_frame", "ag_frame", "tb_frame", "co_code",
    "system", "popen", "remove", "unlink", "rmdir",
})


def _is_safe_python_source(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in _ALLOWED_IMPORTS:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False
            root = node.module.split(".", 1)[0]
            if root not in _ALLOWED_IMPORTS:
                return False
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or node.id.startswith("__"):
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                return False
    return True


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
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("Empty choices in chat completion response")
                if not isinstance(choices[0], dict) or not isinstance(choices[0].get("message"), dict):
                    raise ValueError("Invalid message object in chat completion response")
                content = choices[0]["message"].get("content")
                if not isinstance(content, str):
                    raise ValueError("Missing string content in chat completion response")
                return content
        except urllib.error.HTTPError as he:
            last_exc = he
            if he.code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                ra = he.headers.get("Retry-After") if he.headers else None
                delay = None
                if ra:
                    try:
                        delay = max(0.0, float(ra.strip()))
                    except ValueError:
                        delay = None
                if delay is None:
                    delay = (2 ** attempt) + random.uniform(0.1, 0.8)
                time.sleep(min(delay, 30.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead, json.JSONDecodeError, ValueError) as ue:
            last_exc = ue
            if attempt + 1 < max_retries:
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise
    raise RuntimeError(f"OpenAI chat failed: {last_exc}")


def generate_with_free_cascade(prompt: str) -> tuple[str, str]:
    providers = []
    if os.environ.get("GROQ_API_KEY"):
        providers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"], os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")))
    if os.environ.get("OPENROUTER_API_KEY"):
        providers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"], os.environ.get("OPENROUTER_MODEL", "qwen/qwen3-32b:free")))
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
    pred_ans = extract_boxed(prediction).strip()
    gold_clean = str(gold or "").strip()
    if not pred_ans or not gold_clean:
        return False
    try:
        from math_verify import parse, verify
        return bool(verify(parse(gold_clean), parse(pred_ans)))
    except Exception:
        return pred_ans.replace(" ", "").lower() == gold_clean.replace(" ", "").lower()


def _extract_code_block(text: str) -> str:
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
    return any_blocks[-1].strip() if any_blocks else text.strip()


def verify_code(solution_code: str, test_code: str, timeout_s: int = 5) -> bool:
    if importlib.util.find_spec("pytest") is None:
        print("[data_factory] Warning: pytest not found; verify_code returning False", file=sys.stderr, flush=True)
        return False
    solution_code = _extract_code_block(solution_code)
    test_code = _extract_code_block(test_code)
    if not solution_code or not test_code:
        return False
    if not _is_safe_python_source(solution_code) or not _is_safe_python_source(test_code):
        return False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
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
        for os_key in ("SYSTEMROOT", "WINDIR", "USERPROFILE", "LOCALAPPDATA", "PYTHONUSERBASE"):
            if os_key in os.environ:
                safe_env[os_key] = os.environ[os_key]
        is_posix = os.name == "posix"
        cmd = [
            sys.executable, "-m", "pytest", "-q", "--noconftest",
            "-p", "no:cacheprovider", "-p", "no:pytester",
            "-p", "no:monkeypatch", "-p", "no:tmpdir",
            "--rootdir", tmp, str(p / "test_solution.py"),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=tmp,
                env=safe_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=is_posix,
            )
            def _kill_tree() -> None:
                if is_posix:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                    except (OSError, subprocess.TimeoutExpired):
                        try:
                            proc.kill()
                        except OSError:
                            pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass

            try:
                returncode = proc.wait(timeout=timeout_s)
                return returncode == 0
            except subprocess.TimeoutExpired:
                _kill_tree()
                return False
            except BaseException:
                _kill_tree()
                raise
        except OSError as exc:
            print(f"[data_factory] verify_code OS error: {exc}", file=sys.stderr)
            return False


def deduplicate_prompts(items: list[dict[str, Any]], jaccard_thresh: float = 0.85) -> list[dict[str, Any]]:
    seen_sha: set[str] = set()
    shingles_list: list[set[str]] = []
    inverted: dict[str, list[int]] = {}
    kept: list[dict[str, Any]] = []

    for item in items:
        raw_p = item.get("prompt")
        if not isinstance(raw_p, str):
            continue
        norm = re.sub(r"\s+", " ", raw_p.strip().lower())
        if not norm:
            continue
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in seen_sha:
            continue
        words = norm.split()
        shingles = {" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))}
        candidate_ids: set[int] = set()
        for sh in shingles:
            for cid in inverted.get(sh, ()):
                candidate_ids.add(cid)
        is_dup = False
        for cid in candidate_ids:
            prev = shingles_list[cid]
            inter = len(shingles & prev)
            union = max(1, len(shingles | prev))
            if inter / union >= jaccard_thresh:
                is_dup = True
                break
        if not is_dup:
            seen_sha.add(h)
            idx = len(shingles_list)
            shingles_list.append(shingles)
            for sh in shingles:
                inverted.setdefault(sh, []).append(idx)
            kept.append(item)
    return kept


def _curate_one(item: dict[str, Any], rollouts_per_item: int) -> dict[str, Any] | None:
    task = item.get("task", "math")
    if not isinstance(item.get("prompt"), str):
        raise ValueError("Invalid item schema: 'prompt' must be a string")
    if task == "math" and item.get("gold") is None:
        raise ValueError("Invalid item schema: math task missing 'gold'")
    if task != "math" and not item.get("test_code"):
        raise ValueError(f"Invalid item schema: task {task!r} missing 'test_code'")
    passed_traces: list[str] = []
    provider_failures = 0
    last_exc: Exception | None = None
    for _ in range(rollouts_per_item):
        try:
            trace, _provider = generate_with_free_cascade(item["prompt"])
        except Exception as exc:
            provider_failures += 1
            last_exc = exc
            continue
        ok = verify_math(trace, str(item.get("gold", ""))) if task == "math" else verify_code(trace, str(item.get("test_code", "")))
        if ok:
            passed_traces.append(trace)
    if rollouts_per_item > 0 and provider_failures == rollouts_per_item:
        raise RuntimeError(f"All {rollouts_per_item} rollouts failed: {last_exc}") from last_exc
    effective_rollouts = max(1, rollouts_per_item - provider_failures)
    pass_rate = len(passed_traces) / effective_rollouts
    keep = pass_rate > 0.0 if effective_rollouts <= 1 else (0.0 < pass_rate < 1.0)
    if keep:
        best_trace = max(passed_traces, key=len)
        return {
            "prompt": item["prompt"],
            "gold": item.get("gold", ""),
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
    errors = 0
    timed_out = False
    pending = 0
    max_error_samples = 5
    error_samples: list[str] = []

    def _record_error(msg: str) -> None:
        if len(error_samples) < max_error_samples:
            error_samples.append(msg)

    valid_items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            errors += 1
            _record_error(f"item[{idx}]: expected dict")
            continue
        task = item.get("task", "math")
        if not isinstance(item.get("prompt"), str):
            errors += 1
            _record_error(f"item[{idx}]: invalid or missing 'prompt'")
            continue
        if task == "math" and item.get("gold") is None:
            errors += 1
            _record_error(f"item[{idx}]: math task missing 'gold'")
            continue
        if task != "math" and not item.get("test_code"):
            errors += 1
            _record_error(f"item[{idx}]: task {task!r} missing 'test_code'")
            continue
        valid_items.append(item)

    unique_items = deduplicate_prompts(valid_items)
    curated_count = 0
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_jsonl.parent, prefix=f".{output_jsonl.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with tmp_path.open("w", encoding="utf-8") as out_f:
            if max_workers <= 1 or len(unique_items) <= 1:
                for item in unique_items:
                    try:
                        res = _curate_one(item, rollouts_per_item)
                    except Exception as exc:
                        errors += 1
                        _record_error(str(exc))
                        continue
                    if res is not None:
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_f.flush()
                        curated_count += 1
            else:
                workers = min(max_workers, len(unique_items))
                batch_timeout = min(18000, max(180, math.ceil(len(unique_items) / max(1, workers)) * 180))
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
                futs = [pool.submit(_curate_one, item, rollouts_per_item) for item in unique_items]
                try:
                    for fut in concurrent.futures.as_completed(futs, timeout=batch_timeout):
                        try:
                            res = fut.result()
                            if res is not None:
                                out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                                out_f.flush()
                                curated_count += 1
                        except Exception as exc:
                            errors += 1
                            _record_error(str(exc))
                except concurrent.futures.TimeoutError:
                    timed_out = True
                    pending = sum(1 for fut in futs if not fut.done())
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
        result_path = output_jsonl
        if timed_out:
            partial_path = output_jsonl.with_name(f"{output_jsonl.name}.partial")
            os.replace(tmp_path, partial_path)
            result_path = partial_path
        else:
            os.replace(tmp_path, output_jsonl)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    if error_samples or timed_out:
        print(
            f"[data_factory] curate_s1k_batch errors={errors}, timed_out={timed_out}, "
            f"pending={pending}. Sample ({len(error_samples)}/{errors}): {error_samples}",
            file=sys.stderr,
        )

    return {
        "input": len(raw_items),
        "deduped": len(unique_items),
        "curated": curated_count,
        "errors": errors,
        "timed_out": timed_out,
        "pending": pending,
        "path": str(result_path),
    }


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
