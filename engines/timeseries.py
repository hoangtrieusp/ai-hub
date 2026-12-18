# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Time-series forecasting engine (PatchTST, Chronos fine-tuning and evaluation)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "patchtst",
    "chronos_ft",
    "chronos_eval",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for timeseries engine")


def _compute_forecast_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    import numpy as np

    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size == 0:
        return {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "smape": 0.0}
    diff = yt - yp
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(np.where(denom > 1e-8, 2.0 * np.abs(diff) / denom, 0.0)) * 100.0)
    return {
        "mae": round(mae, 6),
        "mse": round(mse, 6),
        "rmse": round(rmse, 6),
        "smape": round(smape, 4),
    }


def _load_series_windows(
    dataset_path: str,
    context_length: int,
    prediction_length: int,
    target_cols: list[str] | None,
    id_col: str | None,
    timestamp_col: str | None,
    val_ratio: float,
    stride: int,
) -> dict[str, Any]:
    import numpy as np

    try:
        import pandas as pd
    except ImportError:
        raise missing_dep_error("pandas", "timeseries") from None

    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Time-series dataset not found: {dataset_path}")

    df = pd.read_parquet(path) if path.suffix.lower() in (".parquet", ".pq") else pd.read_csv(path)
    if timestamp_col and timestamp_col in df.columns:
        df = df.sort_values(timestamp_col)

    if target_cols:
        cols = [c for c in target_cols if c in df.columns]
        if not cols:
            raise ValueError(f"None of target_cols {target_cols!r} found in {list(df.columns)}")
    else:
        excluded = {c for c in (id_col, timestamp_col) if c}
        cols = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
        if not cols:
            raise ValueError("No numeric target columns found in time-series dataset")

    groups: list[Any] = []
    if id_col and id_col in df.columns:
        for _, grp in df.groupby(id_col, sort=False):
            arr = grp[cols].ffill().fillna(0.0).to_numpy(dtype=np.float32)
            groups.append(arr)
    else:
        arr = df[cols].ffill().fillna(0.0).to_numpy(dtype=np.float32)
        groups.append(arr)

    win_len = context_length + prediction_length
    train_x: list[Any] = []
    train_y: list[Any] = []
    val_x: list[Any] = []
    val_y: list[Any] = []

    for series in groups:
        n = len(series)
        if n < win_len:
            continue
        split_pt = max(win_len, int(n * (1.0 - val_ratio)))
        for start in range(0, split_pt - win_len + 1, max(1, stride)):
            train_x.append(series[start : start + context_length])
            train_y.append(series[start + context_length : start + win_len])
        val_start_min = max(0, split_pt - context_length)
        for start in range(val_start_min, n - win_len + 1, max(1, stride)):
            val_x.append(series[start : start + context_length])
            val_y.append(series[start + context_length : start + win_len])

    if not train_x:
        raise ValueError(
            f"Series too short for context_length={context_length} + prediction_length={prediction_length}"
        )
    if not val_x:
        raise ValueError("Insufficient validation windows after train/val split")
        val_y = train_y[-1:]

    return {
        "train_x": np.stack(train_x, axis=0),  # [N, context_length, C]
        "train_y": np.stack(train_y, axis=0),  # [N, prediction_length, C]
        "val_x": np.stack(val_x, axis=0),
        "val_y": np.stack(val_y, axis=0),
        "num_channels": len(cols),
        "target_cols": cols,
    }


def _train_patchtst(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import PatchTSTConfig, PatchTSTForPrediction

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for patchtst")

    hp = dict(cfg.hyperparams or {})
    context_length = int(hp.get("context_length", 96))
    prediction_length = int(hp.get("prediction_length", 24))
    epochs = int(hp.get("epochs", 15))
    batch_size = int(hp.get("batch_size", 32))
    lr = float(hp.get("learning_rate", 1e-3))
    val_ratio = float(hp.get("val_ratio", 0.2))
    stride = int(hp.get("stride", 1))
    target_cols = hp.get("target_cols") or ([hp["target_col"]] if hp.get("target_col") else None)

    windows = _load_series_windows(
        cfg.dataset_path,
        context_length=context_length,
        prediction_length=prediction_length,
        target_cols=target_cols,
        id_col=hp.get("id_col"),
        timestamp_col=hp.get("timestamp_col"),
        val_ratio=val_ratio,
        stride=stride,
    )
    num_channels = windows["num_channels"]

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if cfg.model_id:
        model = PatchTSTForPrediction.from_pretrained(
            cfg.model_id,
            num_input_channels=num_channels,
            context_length=context_length,
            prediction_length=prediction_length,
            ignore_mismatched_sizes=True,
        )
    else:
        patch_len = int(hp.get("patch_length", min(16, max(4, context_length // 6))))
        model_cfg = PatchTSTConfig(
            num_input_channels=num_channels,
            context_length=context_length,
            prediction_length=prediction_length,
            patch_length=patch_len,
            patch_stride=int(hp.get("patch_stride", max(1, patch_len // 2))),
            d_model=int(hp.get("d_model", 64)),
            num_attention_heads=int(hp.get("num_attention_heads", 4)),
            num_hidden_layers=int(hp.get("num_hidden_layers", 3)),
            ffn_dim=int(hp.get("ffn_dim", 128)),
            dropout=float(hp.get("dropout", 0.1)),
            scaling=str(hp.get("scaling", "std")),
        )
        model = PatchTSTForPrediction(model_cfg)

    model.to(device)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(windows["train_x"]),
            torch.from_numpy(windows["train_y"]),
        ),
        batch_size=min(batch_size, len(windows["train_x"])),
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(windows["val_x"]),
            torch.from_numpy(windows["val_y"]),
        ),
        batch_size=min(batch_size, len(windows["val_x"])),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(hp.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.monotonic()
    best_val_mse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    completed_epochs = 0
    preempted = False
    last_val_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        steps = 0
        for bx, by in train_loader:
            if cb.should_stop():
                preempted = True
                break
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(past_values=bx, future_values=by)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()
        if preempted:
            break

        model.eval()
        preds_all: list[Any] = []
        trues_all: list[Any] = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                pred = model(past_values=bx).prediction_outputs
                preds_all.append(pred.cpu().numpy())
                trues_all.append(by.numpy())
        last_val_metrics = _compute_forecast_metrics(np.concatenate(trues_all, axis=0), np.concatenate(preds_all, axis=0))
        if last_val_metrics["mse"] < best_val_mse:
            best_val_mse = last_val_metrics["mse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_loss = loss_sum / max(1, steps)
        completed_epochs = epoch
        cb.report_step(
            epoch,
            epochs,
            loss=round(train_loss, 6),
            metrics={"val_mae": last_val_metrics["mae"], "val_mse": last_val_metrics["mse"], "val_smape": last_val_metrics["smape"]},
        )

    model.load_state_dict(best_state)
    model.save_pretrained(final_dir)
    elapsed_sec = max(time.monotonic() - t0, 1e-6)

    metrics: dict[str, Any] = {
        "task_type": cfg.task_type,
        "model_id": cfg.model_id or "patchtst_scratch",
        "context_length": context_length,
        "prediction_length": prediction_length,
        "num_channels": num_channels,
        "train_windows": int(len(windows["train_x"])),
        "val_windows": int(len(windows["val_x"])),
        "epochs": completed_epochs,
        "elapsed_sec": round(elapsed_sec, 4),
        **last_val_metrics,
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir)],
        throughput=round(len(windows["train_x"]) * max(1, completed_epochs) / elapsed_sec, 2),
        throughput_unit="windows/sec",
    )


def _run_chronos(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import numpy as np
    import torch

    if not cfg.dataset_path:
        raise ValueError(f"dataset_path is required for {cfg.task_type}")

    hp = dict(cfg.hyperparams or {})
    model_id = cfg.model_id or "amazon/chronos-t5-small"
    context_length = int(hp.get("context_length", 96))
    prediction_length = int(hp.get("prediction_length", 24))
    val_ratio = float(hp.get("val_ratio", 0.2))
    stride = int(hp.get("stride", max(1, prediction_length // 2)))
    num_samples = int(hp.get("num_samples", 20))
    target_cols = hp.get("target_cols") or ([hp["target_col"]] if hp.get("target_col") else None)

    windows = _load_series_windows(
        cfg.dataset_path,
        context_length=context_length,
        prediction_length=prediction_length,
        target_cols=target_cols,
        id_col=hp.get("id_col"),
        timestamp_col=hp.get("timestamp_col"),
        val_ratio=val_ratio,
        stride=stride,
    )

    try:
        from chronos import ChronosPipeline
    except ImportError:
        raise missing_dep_error("chronos-forecasting", "timeseries") from None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    pipeline = ChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=dtype)

    t0 = time.monotonic()
    completed_steps = 0
    preempted = False

    if cfg.task_type == "chronos_ft":
        max_steps = int(hp.get("max_steps", 50))
        lr = float(hp.get("learning_rate", 1e-4))
        batch_size = int(hp.get("batch_size", 8))
        inner_model = pipeline.model.model
        inner_model.train()
        optimizer = torch.optim.AdamW(inner_model.parameters(), lr=lr)

        train_x_1d = windows["train_x"][:, :, 0]  # univariate primary channel
        train_y_1d = windows["train_y"][:, :, 0]
        n_train = len(train_x_1d)
        last_loss = 0.0

        for step in range(1, max_steps + 1):
            if cb.should_stop():
                preempted = True
                break
            idx = np.random.default_rng(cfg.seed + step).integers(0, n_train, size=min(batch_size, n_train))
            ctx_t = torch.tensor(train_x_1d[idx], dtype=torch.float32)
            tgt_t = torch.tensor(train_y_1d[idx], dtype=torch.float32)
            token_ids, attention_mask, scale = pipeline.tokenizer.context_input_transform(ctx_t)
            labels, labels_mask = pipeline.tokenizer.label_input_transform(tgt_t, scale)
            labels = labels.masked_fill(~labels_mask.bool(), -100)

            optimizer.zero_grad(set_to_none=True)
            out = inner_model(
                input_ids=token_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(inner_model.parameters(), 1.0)
            optimizer.step()

            last_loss = float(loss.item())
            completed_steps = step
            if step == 1 or step % max(1, int(hp.get("logging_steps", 10))) == 0 or step == max_steps:
                cb.report_step(step, max_steps, loss=round(last_loss, 6), metrics={"ft_loss": round(last_loss, 6)})

        inner_model.eval()
        inner_model.save_pretrained(final_dir)
    else:
        completed_steps = 1

    # Evaluate zero-shot or fine-tuned Chronos on validation windows
    val_x_1d = windows["val_x"][:, :, 0]
    val_y_1d = windows["val_y"][:, :, 0]
    eval_batch_size = int(hp.get("eval_batch_size", 16))
    preds_list: list[Any] = []
    for start in range(0, len(val_x_1d), eval_batch_size):
        if cb.should_stop():
            preempted = True
            break
        ctx_batch = torch.tensor(val_x_1d[start : start + eval_batch_size], dtype=torch.float32)
        forecast = pipeline.predict(
            ctx_batch,
            prediction_length=prediction_length,
            num_samples=num_samples,
        )  # [B, num_samples, prediction_length]
        median_pred = np.median(forecast.cpu().numpy(), axis=1)
        preds_list.append(median_pred)

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    if preds_list:
        preds_arr = np.concatenate(preds_list, axis=0)
        val_metrics = _compute_forecast_metrics(val_y_1d[: len(preds_arr)], preds_arr)
    else:
        val_metrics = {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "smape": 0.0}

    metrics: dict[str, Any] = {
        "task_type": cfg.task_type,
        "model_id": model_id,
        "context_length": context_length,
        "prediction_length": prediction_length,
        "val_windows": int(len(val_x_1d)),
        "final_step": completed_steps,
        "elapsed_sec": round(elapsed_sec, 4),
        **val_metrics,
    }
    eval_summary_path = atomic_write_json(final_dir / "chronos_eval_summary.json", metrics)
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.report_step(completed_steps, completed_steps, metrics=metrics)
    cb.save_checkpoint(final_dir, completed_steps, metrics)
    cb.log_metrics(metrics)

    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_steps,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(final_dir), str(eval_summary_path)],
        throughput=round(len(val_x_1d) / elapsed_sec, 2),
        throughput_unit="windows/sec",
    )


def train(
    spec: EngineSpec | dict[str, Any],
    work_dir: Path | str,
    callbacks: TrainCallbacks | None = None,
) -> TrainResult:
    cfg = _normalize_spec(spec)
    validate_config(cfg)
    cb = callbacks or TrainCallbacks()
    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise missing_dep_error(exc.name or "torch/transformers", "timeseries") from None

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if cfg.task_type == "patchtst":
        return _train_patchtst(cfg, out_dir, final_dir, cb)
    return _run_chronos(cfg, out_dir, final_dir, cb)
