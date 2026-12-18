# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Thin unified CLI and Python runner for registered multi-model engines."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json
from engines.registry import load_engine_callable, resolve_engine


class _FileCallbacks(TrainCallbacks):
    """Default callbacks that persist metrics atomically and watch stop/wall-clock limits."""

    def __init__(self, metrics_path: Path, max_wall_sec: float = 0.0) -> None:
        self.metrics_path = metrics_path
        self.start_time = time.monotonic()
        self.max_wall_sec = float(max_wall_sec or 0.0)
        self._stop = False
        self.last_metrics: dict[str, Any] = {}

    def request_stop(self) -> None:
        self._stop = True

    def should_stop(self) -> bool:
        if self._stop:
            return True
        if self.max_wall_sec > 0 and self.remaining_wall_sec() <= 0:
            return True
        return False

    def remaining_wall_sec(self) -> float:
        if self.max_wall_sec <= 0:
            return float("inf")
        return max(0.0, self.max_wall_sec - (time.monotonic() - self.start_time))

    def report_step(
        self,
        step: int,
        total_steps: int | None = None,
        loss: float | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        payload: dict[str, Any] = {"step": step}
        if total_steps is not None:
            payload["total_steps"] = total_steps
        if loss is not None:
            payload["loss"] = loss
        if metrics:
            payload.update(metrics)
        self.log_metrics(payload)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.last_metrics.update(metrics)
        atomic_write_json(self.metrics_path, self.last_metrics)

    def save_checkpoint(
        self,
        ckpt_dir: Path | str,
        step: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        target = Path(ckpt_dir)
        target.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata or {})
        meta["step"] = step
        atomic_write_json(target / "checkpoint_meta.json", meta)


def run_spec(spec: EngineSpec, work_dir: Path | str | None = None) -> TrainResult:
    """Resolve and execute an EngineSpec through the lazy registry."""
    entry = resolve_engine(spec.engine, spec.task_type)
    resolved_dir = Path(work_dir or spec.output_dir)
    resolved_dir.mkdir(parents=True, exist_ok=True)

    callbacks = _FileCallbacks(resolved_dir / "metrics.json", max_wall_sec=spec.max_wall_sec)

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        callbacks.request_stop()

    prev_sig = None
    try:
        prev_sig = signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        pass

    try:
        fn = load_engine_callable(entry)
        raw = fn(spec, resolved_dir, callbacks)
        if isinstance(raw, TrainResult):
            result = raw
        elif isinstance(raw, dict):
            result = TrainResult(
                status=str(raw.get("status", "completed")),
                final_step=int(raw.get("final_step", 0) or 0),
                metrics=dict(raw.get("metrics") or {}),
                checkpoint_dir=raw.get("checkpoint_dir"),
                artifact_paths=list(raw.get("artifact_paths") or []),
                throughput=raw.get("throughput"),
                throughput_unit=raw.get("throughput_unit"),
                error=raw.get("error"),
            )
        else:
            result = TrainResult(status="completed", metrics=dict(callbacks.last_metrics))
        atomic_write_json(resolved_dir / "metrics.json", {**callbacks.last_metrics, **result.metrics, "status": result.status})
        return result
    finally:
        if prev_sig is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sig)
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified AI-Hub multi-model engine runner")
    parser.add_argument("--spec-json", help="Path to JSON file describing EngineSpec")
    parser.add_argument("--engine", default="qlora", help="Engine name or alias")
    parser.add_argument("--task-type", default="", help="Explicit registry task_type")
    parser.add_argument("--config-json", default="{}", help="Inline JSON config or path to JSON")
    parser.add_argument("--work-dir", default="./outputs", help="Working/output directory")
    parser.add_argument("--max-wall-sec", type=float, default=0.0, help="Optional wall-clock limit")
    args = parser.parse_args(argv)

    if args.spec_json:
        spec_data = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        spec = EngineSpec.from_dict(spec_data)
    else:
        cfg_arg = args.config_json.strip()
        if cfg_arg and Path(cfg_arg).is_file():
            cfg = json.loads(Path(cfg_arg).read_text(encoding="utf-8"))
        else:
            cfg = json.loads(cfg_arg or "{}")
        spec = EngineSpec.from_dict(
            {
                **cfg,
                "engine": args.engine,
                "task_type": args.task_type or cfg.get("task_type", ""),
                "output_dir": args.work_dir,
                "max_wall_sec": args.max_wall_sec or cfg.get("max_wall_sec", 0.0),
            }
        )

    try:
        result = run_spec(spec, work_dir=args.work_dir)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), ensure_ascii=False))
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
