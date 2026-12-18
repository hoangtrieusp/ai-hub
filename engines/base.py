# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Shared contracts and helpers for all AI-Hub training and evaluation engines."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass
class EngineSpec:
    """Normalized execution specification passed to any registered engine."""

    engine: str
    task_type: str
    family: str = "llm"
    modality: str = "text"
    model_id: str = ""
    dataset_path: str | None = None
    dataset_url: str | None = None
    output_dir: str = "./outputs"
    hyperparams: dict[str, Any] = field(default_factory=dict)
    resume_dir: str | None = None
    max_wall_sec: float = 0.0
    backend: str = "local_4060"
    stage: str = "train"
    job_id: str = ""
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EngineSpec:
        known = {
            "engine",
            "task_type",
            "family",
            "modality",
            "model_id",
            "dataset_path",
            "dataset_url",
            "output_dir",
            "hyperparams",
            "resume_dir",
            "max_wall_sec",
            "backend",
            "stage",
            "job_id",
            "seed",
            "extra",
        }
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = dict(data.get("extra") or {})
        for key, value in data.items():
            if key in known and key != "extra":
                kwargs[key] = value
            elif key != "extra":
                extra[key] = value
        kwargs.setdefault("engine", "qlora")
        if "task_type" not in kwargs or not kwargs["task_type"]:
            from engines.registry import resolve_engine
            try:
                _entry = resolve_engine(str(kwargs["engine"]), None)
                kwargs["task_type"] = _entry.task_type
                kwargs.setdefault("family", _entry.family)
                kwargs.setdefault("modality", _entry.modality)
            except ValueError:
                kwargs["task_type"] = "sft_lora"
        kwargs["extra"] = extra
        return cls(**kwargs)


@dataclass
class TrainResult:
    """Standardized result returned by an engine entrypoint."""

    status: str = "completed"
    final_step: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    checkpoint_dir: str | None = None
    artifact_paths: list[str] = field(default_factory=list)
    throughput: float | None = None
    throughput_unit: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "final_step": self.final_step,
            "metrics": self.metrics,
            "checkpoint_dir": self.checkpoint_dir,
            "artifact_paths": list(self.artifact_paths),
            "throughput": self.throughput,
            "throughput_unit": self.throughput_unit,
            "error": self.error,
        }


class TrainCallbacks:
    """Callback interface allowing engines to report progress and handle preemption."""

    def report_step(
        self,
        step: int,
        total_steps: int | None = None,
        loss: float | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        return None

    def should_stop(self) -> bool:
        return False

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        return None

    def save_checkpoint(
        self,
        ckpt_dir: Path | str,
        step: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        return None

    def remaining_wall_sec(self) -> float:
        return float("inf")


@runtime_checkable
class EngineProtocol(Protocol):
    """Protocol implemented by every lazy-loaded engine module."""

    def train(
        self,
        spec: EngineSpec,
        work_dir: Path,
        callbacks: TrainCallbacks,
    ) -> TrainResult: ...


def atomic_write_json(path: Path | str, data: dict[str, Any]) -> Path:
    """Atomically write JSON via a sibling temp file + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def validate_config_keys(
    config: dict[str, Any],
    *,
    required: tuple[str, ...] = (),
    allowed: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Validate required and optionally allowed keys in an engine config dict."""
    if not isinstance(config, dict):
        raise ValueError("Engine config must be a dict")
    missing = [k for k in required if config.get(k) in (None, "")]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")
    if allowed is not None:
        allowed_set = set(allowed)
        unknown = sorted(k for k in config.keys() if k not in allowed_set)
        if unknown:
            raise ValueError(f"Unknown config keys: {', '.join(unknown)}")
    return config


def missing_dep_error(pkg: str, extra: str) -> RuntimeError:
    """Build a consistent error message for missing optional engine dependencies."""
    return RuntimeError(
        f"Missing optional dependency '{pkg}'. Install with: pip install -e '.[{extra}]'"
    )
