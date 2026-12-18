# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import concurrent.futures
import datetime
import email.utils
import hashlib
import http.client
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    import resource as _resource
except ImportError:
    _resource = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB

_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "decimal", "fractions", "random", "statistics",
    "itertools", "functools", "collections", "heapq",
    "bisect", "array", "copy", "re", "dataclasses",
    "enum", "json", "datetime", "time", "numbers", "abc", "solution",
})
_FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "breakpoint", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "memoryview", "type", "object", "super", "format", "format_map",
    "exit", "quit", "help",
})
_FORBIDDEN_ATTRS = frozenset({
    "f_globals", "f_builtins", "f_locals", "f_back",
    "gi_frame", "cr_frame", "ag_frame", "tb_frame", "co_code",
    "system", "popen", "remove", "unlink", "rmdir",
    "format", "format_map",
})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) blocked to protect credentials",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    s = value.strip()
    try:
        delay = float(s)
        return max(0.0, delay) if math.isfinite(delay) else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return max(0.0, (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _is_safe_python_source(code: str) -> bool:
    if not isinstance(code, str) or "\x00" in code:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    try:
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
    except RecursionError:
        return False
    return True


def _openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int = 1024,
    max_retries: int = 3,
    timeout: float = 45.0,
) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string")
    clean_base = base_url.strip().rstrip("/")
    parsed_url = urllib.parse.urlparse(clean_base)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        raise ValueError(
            f"base_url must use http:// or https:// with a non-empty hostname (got {base_url!r})"
        )
    if parsed_url.username is not None or parsed_url.password is not None:
        raise ValueError(f"base_url must not contain userinfo (got {base_url!r})")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    last_exc: Exception | None = None
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        req = urllib.request.Request(
            f"{clean_base}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "AI-Hub-DataFactory/2.0",
            },
            method="POST",
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
                raw_bytes = resp.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw_bytes) > _MAX_RESPONSE_BYTES:
                    raise ValueError(
                        f"Chat completion response exceeded maximum size of {_MAX_RESPONSE_BYTES} bytes"
                    )
                data = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object in chat completion response")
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
            retryable = he.code in (429, 502, 503, 504) and attempt + 1 < attempts
            delay = _parse_retry_after(he.headers.get("Retry-After") if he.headers else None) if retryable else None
            try:
                he.close()
            except Exception:
                pass
            if retryable:
                if delay is None:
                    delay = (2 ** attempt) + random.uniform(0.1, 0.8)
                time.sleep(min(delay, 30.0))
                continue
            raise
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.HTTPException,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as ue:
            last_exc = ue
            if attempt + 1 < attempts:
                time.sleep((2 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise
    raise RuntimeError(f"OpenAI chat failed: {last_exc}")


def generate_with_free_cascade(prompt: str) -> tuple[str, str]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    providers = []
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        providers.append(("groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"].strip(), os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")))
    if (os.environ.get("OPENROUTER_API_KEY") or "").strip():
        providers.append(("openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"].strip(), os.environ.get("OPENROUTER_MODEL", "qwen/qwen3-32b:free")))
    providers.append(("local_4060", os.environ.get("LOCAL_OPENAI_URL", "http://127.0.0.1:8000/v1"), "local", os.environ.get("LOCAL_MODEL_ID", "local-8b")))

    provider_errors: list[str] = []
    for name, url, key, model in providers:
        try:
            text = _openai_chat(url, key, model, prompt)
            return text, name
        except Exception as exc:
            provider_errors.append(f"{name}: {exc}")
            continue
    raise RuntimeError(f"All free synthesis providers failed: {'; '.join(provider_errors)}")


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
            if ch == "\\" and i + 1 < len(text) and text[i + 1] in "\\{}":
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
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _verify_math_no_signal(gold_clean: str, pred_ans: str, timeout_s: float = 5.0) -> bool:
    """Thread-safe math_verify path that avoids signal.SIGALRM and enforces a real timeout."""
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0:
        raise ValueError(f"timeout_s must be finite and > 0 (got {timeout_s!r})")
    timeout_val = float(timeout_s)

    def _run_verify() -> bool:
        from math_verify.grader import sympy_expr_eq
        from math_verify.parser import (
            ExprExtractionConfig,
            LatexExtractionConfig,
            extract_target_from_pred,
            get_extraction_regexes,
        )
        from sympy import Basic, MatrixBase

        target_res = get_extraction_regexes([LatexExtractionConfig(), ExprExtractionConfig()])
        gold_list = extract_target_from_pred(
            gold_clean, target_res, fallback_mode="first_match", extraction_mode="any_match"
        )
        pred_list = extract_target_from_pred(
            pred_ans, target_res, fallback_mode="first_match", extraction_mode="any_match"
        )
        for g in gold_list:
            for p in pred_list:
                if isinstance(g, (Basic, MatrixBase)) and isinstance(p, (Basic, MatrixBase)):
                    if sympy_expr_eq(g, p, 6, 15, True):
                        return True
                elif isinstance(g, str) and isinstance(p, str):
                    g_s, p_s = g.strip(), p.strip()
                    if g_s and p_s and g_s == p_s:
                        return True
        return False

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    timed_out = False
    try:
        fut = pool.submit(_run_verify)
        return bool(fut.result(timeout=timeout_val))
    except concurrent.futures.TimeoutError:
        timed_out = True
        print(f"[data_factory] _verify_math_no_signal timed out after {timeout_val}s", file=sys.stderr, flush=True)
        return False
    finally:
        if timed_out:
            pool.shutdown(wait=False, cancel_futures=True)
            _detach_pool_threads(pool)
        else:
            pool.shutdown(wait=True)


def verify_math(prediction: str, gold: str) -> bool:
    pred_ans = extract_boxed(prediction).strip()
    gold_clean = str(gold or "").strip()
    if not pred_ans or not gold_clean:
        return False
    try:
        from math_verify import parse, verify
    except ImportError:
        return pred_ans.replace(" ", "").lower() == gold_clean.replace(" ", "").lower()
    try:
        # math-verify==0.7.0 uses signal.alarm(int) on POSIX, which rejects None
        # and raises ValueError outside the main thread.
        if os.name == "posix" and threading.current_thread() is not threading.main_thread():
            return _verify_math_no_signal(gold_clean, pred_ans)
        return bool(
            verify(
                parse(gold_clean, parsing_timeout=5),
                parse(pred_ans, parsing_timeout=5),
                timeout_seconds=5,
            )
        )
    except Exception as exc:
        print(f"[data_factory] verify_math error: {exc}", file=sys.stderr, flush=True)
        return False


def _extract_code_block(text: str) -> str:
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
    return any_blocks[-1].strip() if any_blocks else text.strip()


_TEST_RUNNER_SRC = """\
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_solution

for _name, _obj in list(vars(test_solution).items()):
    if _name.startswith("test_") and callable(_obj):
        _obj()
"""


def _make_posix_preexec(timeout_s: int):
    if _resource is None:
        return None
    raw_limits: list[tuple[int, int]] = [
        (_resource.RLIMIT_CPU, max(1, int(timeout_s) + 1)),
        (_resource.RLIMIT_FSIZE, 10 * 1024 * 1024),
        (_resource.RLIMIT_AS, 512 * 1024 * 1024),
    ]
    if hasattr(_resource, "RLIMIT_NPROC"):
        raw_limits.append((_resource.RLIMIT_NPROC, 64))

    resolved_limits: list[tuple[int, tuple[int, int]]] = []
    for res_id, soft_target in raw_limits:
        try:
            _cur_soft, cur_hard = _resource.getrlimit(res_id)
            if cur_hard != _resource.RLIM_INFINITY:
                target = min(soft_target, cur_hard)
                hard = cur_hard
            else:
                target = soft_target
                hard = target
            resolved_limits.append((res_id, (target, hard)))
        except (ValueError, OSError):
            pass

    if not resolved_limits:
        return None

    limits_tuple = tuple(resolved_limits)
    setrlimit = _resource.setrlimit

    def _apply_limits() -> None:
        for res_id, pair in limits_tuple:
            try:
                setrlimit(res_id, pair)
            except (ValueError, OSError):
                pass

    return _apply_limits


def verify_code(solution_code: str, test_code: str, timeout_s: int = 5) -> bool:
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
        runner_path = p / "_runner.py"
        runner_path.write_text(_TEST_RUNNER_SRC, encoding="utf-8")
        safe_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": tmp,
            "TEMP": tmp,
            "TMP": tmp,
        }
        for os_key in ("SYSTEMROOT", "WINDIR", "USERPROFILE", "LOCALAPPDATA"):
            if os_key in os.environ:
                safe_env[os_key] = os.environ[os_key]
        is_posix = os.name == "posix"
        cmd = [sys.executable, "-I", str(runner_path)]
        try:
            popen_kwargs: dict[str, Any] = {
                "cwd": tmp,
                "env": safe_env,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if is_posix:
                popen_kwargs["start_new_session"] = True
                preexec = _make_posix_preexec(timeout_s)
                if preexec is not None:
                    popen_kwargs["preexec_fn"] = preexec
            proc = subprocess.Popen(cmd, **popen_kwargs)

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
        if raw_p is None and "question" in item:
            raw_p = item.get("question")
        if not isinstance(raw_p, str):
            continue
        norm = re.sub(r"\s+", " ", unicodedata.normalize("NFC", raw_p).strip().lower())
        if not norm:
            continue
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen_sha:
            continue
        words = norm.split()
        if len(words) < 5:
            shingles = set(words)
        else:
            shingles = {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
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


def _validate_rollout_item(item: Any) -> tuple[str, str]:
    if not isinstance(item, dict):
        raise ValueError("Invalid item schema: expected dict")
    task = item.get("task", "math")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Invalid item schema: 'task' must be a non-empty string")
    task = task.strip()
    raw_prompt = item.get("prompt")
    if raw_prompt is None and "question" in item:
        raw_prompt = item.get("question")
    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raise ValueError("Invalid item schema: 'prompt' (or 'question') must be a non-empty string")
    if task == "math":
        gold = item.get("gold")
        if gold is None or isinstance(gold, (bool, dict, list)) or not str(gold).strip():
            raise ValueError("Invalid item schema: math task missing non-empty 'gold'")
    else:
        test_code = item.get("test_code")
        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError(f"Invalid item schema: task {task!r} missing non-empty string 'test_code'")
    return raw_prompt, task


def _curate_one(item: dict[str, Any], rollouts_per_item: int) -> dict[str, Any] | None:
    if isinstance(rollouts_per_item, bool) or not isinstance(rollouts_per_item, int) or rollouts_per_item < 1:
        raise ValueError("rollouts_per_item must be an integer >= 1")
    prompt_text, task = _validate_rollout_item(item)
    passed_traces: list[str] = []
    provider_failures = 0
    last_exc: Exception | None = None
    for _ in range(rollouts_per_item):
        try:
            trace, _provider = generate_with_free_cascade(prompt_text)
        except Exception as exc:
            provider_failures += 1
            last_exc = exc
            continue
        ok = verify_math(trace, str(item.get("gold", ""))) if task == "math" else verify_code(trace, str(item.get("test_code", "")))
        if ok:
            passed_traces.append(trace)
    if provider_failures == rollouts_per_item:
        raise RuntimeError(f"All {rollouts_per_item} rollouts failed: {last_exc}") from last_exc
    effective_rollouts = max(1, rollouts_per_item - provider_failures)
    pass_rate = len(passed_traces) / effective_rollouts
    keep = pass_rate > 0.0 if rollouts_per_item == 1 else (0.0 < pass_rate < 1.0)
    if keep:
        best_trace = max(passed_traces, key=len)
        return {
            "prompt": prompt_text,
            "gold": item.get("gold", ""),
            "pass_rate": round(pass_rate, 3),
            "text": f"User: {prompt_text}\nAssistant: {best_trace}",
        }
    return None


def _detach_pool_threads(pool: concurrent.futures.ThreadPoolExecutor) -> None:
    try:
        import concurrent.futures.thread as _cf_thread
        threads = getattr(pool, "_threads", ())
        for t in list(threads):
            _cf_thread._threads_queues.pop(t, None)
    except Exception:
        pass


def curate_s1k_batch(
    raw_items: list[dict[str, Any]],
    rollouts_per_item: int = 3,
    output_jsonl: Path = Path("curated_s1k.jsonl"),
    max_workers: int = 4,
) -> dict[str, Any]:
    if isinstance(rollouts_per_item, bool) or not isinstance(rollouts_per_item, int) or rollouts_per_item < 1:
        raise ValueError("rollouts_per_item must be an integer >= 1")
    if isinstance(max_workers, bool):
        raise ValueError(f"max_workers must be an integer between 1 and 64 (got {max_workers!r})")
    try:
        workers_limit = int(max_workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_workers must be an integer between 1 and 64 (got {max_workers!r})") from exc
    if not isinstance(max_workers, int) and str(max_workers).strip() != str(workers_limit):
        raise ValueError(f"max_workers must be an integer between 1 and 64 (got {max_workers!r})")
    if not (1 <= workers_limit <= 64):
        raise ValueError(f"max_workers must be an integer between 1 and 64 (got {max_workers!r})")
    max_workers = workers_limit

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
        try:
            prompt_text, _task = _validate_rollout_item(item)
        except ValueError as exc:
            errors += 1
            _record_error(f"item[{idx}]: {exc}")
            continue
        if "prompt" not in item or item.get("prompt") is None:
            normalized = dict(item)
            normalized["prompt"] = prompt_text
            valid_items.append(normalized)
        else:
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
                    if timed_out:
                        _detach_pool_threads(pool)
            out_f.flush()
            try:
                os.fsync(out_f.fileno())
            except OSError:
                pass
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

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, default=Path("curated_s1k.jsonl"))
    parser.add_argument("--rollouts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.rollouts <= 0:
        parser.error("--rollouts must be > 0")
    if args.workers < 1 or args.workers > 64:
        parser.error("--workers must be between 1 and 64")

    items: list[dict[str, Any]] = []
    parse_errors = 0
    for lineno, ln in enumerate(args.input_jsonl.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            items.append(obj)
        except json.JSONDecodeError as exc:
            parse_errors += 1
            print(f"[data_factory] Skipping invalid JSON on line {lineno}: {exc}", file=sys.stderr, flush=True)

    result = curate_s1k_batch(
        items,
        rollouts_per_item=args.rollouts,
        output_jsonl=args.output_jsonl,
        max_workers=args.workers,
    )
    if parse_errors:
        result["input"] += parse_errors
        result["errors"] += parse_errors

    print(json.dumps(result, ensure_ascii=False))
    sys.stdout.flush()
    sys.stderr.flush()
    if result["timed_out"]:
        os._exit(1)
    if result["curated"] == 0 and result["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
