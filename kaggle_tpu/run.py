# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

import os
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REQUIRED_ENV_KEYS = ("AI_HUB_URL", "AI_HUB_WORKER_TOKEN", "HF_TOKEN", "HF_CKPT_REPO")

# P1-40: Guard __file__ for Kaggle notebook runner and append (not insert(0)) to preserve bundle priority.
if "__file__" in globals():
    _repo_parent = str(Path(__file__).resolve().parent.parent)
    if _repo_parent not in sys.path:
        sys.path.append(_repo_parent)

from huggingface_hub import HfApi, hf_hub_download
from worker_wrapper import parse_wall_seconds, run_resilient_job, sha256_file, validate_worker_env

_api: HfApi | None = None

_PERMANENT_HTTP_RE = re.compile(
    r"(?:HTTP(?:/[0-9.]+)?\s*|STATUS\s*(?:CODE)?\s*[:=]?\s*)(?:401|403|404)\b"
    r"|\b(?:401|403|404)\s*[-:]?\s*(?:CLIENT\s+ERROR|UNAUTHORIZED|FORBIDDEN|NOT\s+FOUND)\b"
)


def _load_kaggle_secrets() -> None:
    missing_env_keys = [k for k in _REQUIRED_ENV_KEYS if not (os.environ.get(k) or "").strip()]
    if missing_env_keys:
        from kaggle_secrets import UserSecretsClient

        secrets = UserSecretsClient()
        for key in missing_env_keys:
            try:
                val = (secrets.get_secret(key) or "").strip()
            except Exception as exc:
                raise RuntimeError(f"Missing required Kaggle secret: {key}") from exc
            if not val:
                raise RuntimeError(f"Missing required Kaggle secret (empty value): {key}")
            os.environ[key] = val
    for key in _REQUIRED_ENV_KEYS:
        os.environ[key] = os.environ[key].strip()


def _get_api() -> HfApi:
    global _api
    if _api is None:
        _api = HfApi(token=os.environ["HF_TOKEN"].strip())
    return _api


def _get_repo_id() -> str:
    return os.environ["HF_CKPT_REPO"].strip()


def _is_permanent_hf_error(exc: Exception) -> bool:
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if status in (401, 403, 404):
        return True
    code = getattr(exc, "code", None)
    if code in (401, 403, 404):
        return True
    msg = str(exc).upper()
    # P1-39: Anchor 401/403/404 to HTTP status context so job_id/request_id numbers never false-match.
    if _PERMANENT_HTTP_RE.search(msg):
        return True
    return any(tok in msg for tok in ("UNAUTHORIZED", "FORBIDDEN", "NOT FOUND"))


def _validate_remote_key(remote_key: str) -> str:
    if (
        not isinstance(remote_key, str)
        or not remote_key
        or remote_key.startswith("/")
        or "\\" in remote_key
        or "\x00" in remote_key
        or ".." in Path(remote_key).parts
    ):
        raise ValueError(f"Invalid checkpoint remote_key path: {remote_key!r}")
    return remote_key


def _content_addressed_key(remote_key: str, digest: str) -> str:
    short = digest[:12]
    if short in remote_key:
        return remote_key
    p = Path(remote_key)
    if p.suffix:
        return str(p.with_name(f"{p.stem}_{short}{p.suffix}")).replace("\\", "/")
    return f"{remote_key}_{short}"


def upload_ckpt(local_path: Path, remote_key: str) -> str:
    _validate_remote_key(remote_key)
    api = _get_api()
    repo_id = _get_repo_id()
    # P0-20: Content-addressed HF upload key prevents stale worker overwrite.
    ca_key = _validate_remote_key(_content_addressed_key(remote_key, sha256_file(local_path)))
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"ckpts/{ca_key}",
                repo_id=repo_id,
                repo_type="model",
            )
            return f"hf://{repo_id}/ckpts/{ca_key}"
        except Exception as exc:
            last_exc = exc
            if _is_permanent_hf_error(exc):
                raise RuntimeError(f"Permanent HF error uploading checkpoint {ca_key}: {exc}") from exc
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Failed to upload checkpoint {ca_key} after 3 attempts") from last_exc


def load_ckpt(uri: str, expected_sha: str, dst: Path) -> None:
    repo_id = _get_repo_id()
    prefix = f"hf://{repo_id}/"
    if not uri.startswith(prefix):
        raise ValueError(f"Unsupported checkpoint URI for {repo_id}: {uri}")
    rel = uri[len(prefix):]
    if not rel or rel.startswith("/") or "\\" in rel or ".." in Path(rel).parts:
        raise ValueError(f"Invalid checkpoint path in URI: {uri}")
    last_exc: Exception | None = None
    downloaded: Path | None = None
    for attempt in range(1, 4):
        try:
            cand = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    repo_type="model",
                    token=os.environ["HF_TOKEN"].strip(),
                    force_download=(attempt > 1),
                )
            )
        except Exception as exc:
            last_exc = exc
            if _is_permanent_hf_error(exc):
                raise RuntimeError(f"Permanent HF error downloading checkpoint {uri}: {exc}") from exc
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
            continue
        if sha256_file(cand) != expected_sha:
            last_exc = RuntimeError(f"SHA-256 mismatch on {uri}")
            try:
                cand.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < 3:
                time.sleep(2 ** (attempt - 1))
            continue
        downloaded = cand
        break
    if downloaded is None:
        raise RuntimeError(f"Failed to download/verify checkpoint {uri} after 3 attempts") from last_exc
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{dst.name}.",
            suffix=".tmp",
            dir=str(dst.parent),
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            with downloaded.open("rb") as src_f:
                shutil.copyfileobj(src_f, tmp_f)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def train_step(cfg: dict[str, Any], step: int, batch_idx: list[int]) -> tuple[float, float]:
    model_id = str(cfg.get("model_id") or "").strip()
    if model_id != "smoke-test":
        raise RuntimeError(
            f"Unsupported model_id for kaggle_tpu: {model_id!r}. "
            "kaggle_tpu currently supports 'smoke-test' only; route CUDA Unsloth jobs to kaggle_t4 or modal_l4/a100."
        )
    return 1.0 / (step + 1), 0.5


def save_ckpt(path: Path, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            tmp_f.write(f"kaggle-tpu-step-{step}".encode())
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> None:
    if os.environ.get("AI_HUB_ALLOW_TPU_SMOKE_TEST") != "1" and os.environ.get("AI_HUB_SMOKE_TEST") != "1":
        raise RuntimeError(
            "kaggle_tpu/run.py train_step is currently a smoke-test stub; "
            "refusing production training (set AI_HUB_ALLOW_TPU_SMOKE_TEST=1 to run smoke test)."
        )
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("CKPT_TMP_DIR", "/kaggle/working/ai_hub_ckpts")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/kaggle/working/jax_cache")
    _load_kaggle_secrets()
    validate_worker_env()
    claim_engine = (os.environ.get("AI_HUB_ENGINE") or "llm").strip().lower() or "llm"
    run_resilient_job(
        backend="kaggle_tpu",
        worker_instance_id=f"kaggle-tpu-{socket.gethostname()}",
        train_step_fn=train_step,
        save_ckpt_fn=save_ckpt,
        upload_ckpt_fn=upload_ckpt,
        load_ckpt_fn=load_ckpt,
        engine=claim_engine,
        max_wall_seconds=min(parse_wall_seconds(30600), 31800),
    )


if __name__ == "__main__":
    main()
