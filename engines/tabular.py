# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Tabular and classical ML training engine (XGBoost, LightGBM, CatBoost, scikit-learn, PyTorch MLP)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "xgboost",
    "lightgbm",
    "catboost",
    "sklearn",
    "pytorch_mlp",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for tabular engine")


def _load_dataframe(dataset_path: str) -> Any:
    try:
        import pandas as pd
    except ImportError:
        raise missing_dep_error("pandas", "tabular") from None

    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Tabular dataset file not found: {dataset_path}")

    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=(suffix == ".jsonl"))
    raise ValueError(f"Unsupported tabular dataset extension {suffix!r} (expected .csv, .tsv, .parquet, .jsonl)")


def _preprocess_dataframe(
    df: Any,
    target_col: str,
    problem_type: str,
    val_ratio: float,
    seed: int,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    if target_col not in df.columns:
        raise ValueError(f"target_col {target_col!r} not found in dataset columns: {list(df.columns)}")
    if len(df) < 2:
        raise ValueError(f"Tabular dataset must have at least 2 rows, got {len(df)}")

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("Tabular dataset has fewer than 2 non-null target rows")

    feature_cols = [c for c in df.columns if c != target_col]
    if not feature_cols:
        raise ValueError("Tabular dataset has no feature columns after excluding target_col")

    X_df = df[feature_cols].copy()
    y_raw = df[target_col].copy()

    # Deterministic train/val split before computing imputation statistics to avoid leakage
    rng = np.random.default_rng(seed)
    n_rows = len(df)
    val_size = max(1, min(n_rows - 1, int(round(n_rows * val_ratio))))
    indices = np.arange(n_rows)

    norm_problem = problem_type.strip().lower()
    if norm_problem not in ("classification", "regression"):
        raise ValueError(f"Unsupported problem_type {problem_type!r}; expected 'classification' or 'regression'")

    label_classes: list[Any] | None = None
    if norm_problem == "classification":
        codes, uniques = pd.factorize(y_raw, sort=True)
        y_all = codes.astype(np.int64)
        label_classes = [u.item() if hasattr(u, "item") else u for u in uniques]
        # Stratified split when each class has >= 2 samples
        val_idx_parts: list[Any] = []
        train_idx_parts: list[Any] = []
        for cls_id in range(len(label_classes)):
            cls_idx = indices[y_all == cls_id]
            rng.shuffle(cls_idx)
            n_cls_val = max(1, int(round(len(cls_idx) * val_ratio))) if len(cls_idx) >= 2 else 0
            if n_cls_val >= len(cls_idx):
                n_cls_val = len(cls_idx) - 1
            val_idx_parts.append(cls_idx[:n_cls_val])
            train_idx_parts.append(cls_idx[n_cls_val:])
        val_idx = np.concatenate(val_idx_parts) if val_idx_parts else np.array([], dtype=np.int64)
        train_idx = np.concatenate(train_idx_parts) if train_idx_parts else np.array([], dtype=np.int64)
        if len(val_idx) == 0 or len(train_idx) == 0:
            rng.shuffle(indices)
            val_idx = indices[:val_size]
            train_idx = indices[val_size:]
    else:
        y_all = pd.to_numeric(y_raw, errors="raise").to_numpy(dtype=np.float32)
        rng.shuffle(indices)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]

    X_train_df = X_df.iloc[train_idx].copy()
    X_val_df = X_df.iloc[val_idx].copy()

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    category_maps: dict[str, dict[str, int]] = {}
    numeric_medians: dict[str, float] = {}

    for col in feature_cols:
        if pd.api.types.is_bool_dtype(X_train_df[col]):
            X_train_df[col] = X_train_df[col].astype(np.float32)
            X_val_df[col] = X_val_df[col].astype(np.float32)
            numeric_cols.append(col)
        elif pd.api.types.is_numeric_dtype(X_train_df[col]):
            median_val = float(X_train_df[col].median()) if not X_train_df[col].isna().all() else 0.0
            if math.isnan(median_val) or math.isinf(median_val):
                median_val = 0.0
            numeric_medians[col] = median_val
            X_train_df[col] = X_train_df[col].fillna(median_val).astype(np.float32)
            X_val_df[col] = X_val_df[col].fillna(median_val).astype(np.float32)
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
            tr_str = X_train_df[col].fillna("__MISSING__").astype(str)
            va_str = X_val_df[col].fillna("__MISSING__").astype(str)
            vocab = {v: i for i, v in enumerate(sorted(tr_str.unique().tolist()))}
            category_maps[col] = vocab
            X_train_df[col] = tr_str.map(vocab).fillna(-1).astype(np.float32)
            X_val_df[col] = va_str.map(vocab).fillna(-1).astype(np.float32)

    X_train = X_train_df.to_numpy(dtype=np.float32)
    X_val = X_val_df.to_numpy(dtype=np.float32)
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]

    return {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "numeric_medians": numeric_medians,
        "category_maps": category_maps,
        "label_classes": label_classes,
        "num_classes": len(label_classes) if label_classes is not None else 0,
        "problem_type": norm_problem,
    }


def _compute_metrics(y_true: Any, y_pred: Any, problem_type: str, num_classes: int = 0) -> dict[str, float]:
    import numpy as np

    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    if problem_type == "classification":
        y_t_int = y_t.astype(np.int64)
        y_p_int = y_p.astype(np.int64)
        accuracy = float(np.mean(y_t_int == y_p_int)) if len(y_t_int) > 0 else 0.0
        classes = sorted(set(y_t_int.tolist()) | set(y_p_int.tolist()))
        if num_classes == 2 or (num_classes == 0 and len(classes) <= 2):
            pos = 1
            tp = float(np.sum((y_t_int == pos) & (y_p_int == pos)))
            fp = float(np.sum((y_t_int != pos) & (y_p_int == pos)))
            fn = float(np.sum((y_t_int == pos) & (y_p_int != pos)))
            denom = 2.0 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        else:
            f1_vals: list[float] = []
            for c in classes:
                tp = float(np.sum((y_t_int == c) & (y_p_int == c)))
                fp = float(np.sum((y_t_int != c) & (y_p_int == c)))
                fn = float(np.sum((y_t_int == c) & (y_p_int != c)))
                denom = 2.0 * tp + fp + fn
                f1_vals.append((2.0 * tp / denom) if denom > 0 else 0.0)
            f1 = float(np.mean(f1_vals)) if f1_vals else 0.0
        return {"accuracy": round(accuracy, 6), "f1": round(f1, 6)}

    y_t_f = y_t.astype(np.float64)
    y_p_f = y_p.astype(np.float64)
    diff = y_t_f - y_p_f
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_t_f - float(np.mean(y_t_f))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"rmse": round(rmse, 6), "mae": round(mae, 6), "r2": round(r2, 6)}


def _fit_xgboost(
    data: dict[str, Any],
    hp: dict[str, Any],
    seed: int,
    final_dir: Path,
) -> tuple[Any, Path, int]:
    import xgboost as xgb

    problem_type = data["problem_type"]
    n_estimators = int(hp.get("n_estimators", 200))
    common_kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": int(hp.get("max_depth", 6)),
        "learning_rate": float(hp.get("learning_rate", 0.05)),
        "subsample": float(hp.get("subsample", 0.8)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "n_jobs": int(hp.get("n_jobs", -1)),
        "tree_method": str(hp.get("tree_method", "hist")),
    }
    if hp.get("early_stopping_rounds"):
        common_kwargs["early_stopping_rounds"] = int(hp["early_stopping_rounds"])

    if problem_type == "classification":
        if data["num_classes"] > 2:
            common_kwargs.setdefault("objective", "multi:softprob")
            common_kwargs["num_class"] = data["num_classes"]
        model = xgb.XGBClassifier(**common_kwargs)
    else:
        model = xgb.XGBRegressor(**common_kwargs)

    model.fit(
        data["X_train"],
        data["y_train"],
        eval_set=[(data["X_val"], data["y_val"])],
        verbose=False,
    )
    preds = model.predict(data["X_val"])
    model_path = final_dir / "model.json"
    model.save_model(str(model_path))
    return preds, model_path, n_estimators


def _fit_lightgbm(
    data: dict[str, Any],
    hp: dict[str, Any],
    seed: int,
    final_dir: Path,
) -> tuple[Any, Path, int]:
    import lightgbm as lgb

    problem_type = data["problem_type"]
    n_estimators = int(hp.get("n_estimators", 200))
    common_kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "num_leaves": int(hp.get("num_leaves", 31)),
        "max_depth": int(hp.get("max_depth", -1)),
        "learning_rate": float(hp.get("learning_rate", 0.05)),
        "subsample": float(hp.get("subsample", 0.8)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.8)),
        "random_state": seed,
        "n_jobs": int(hp.get("n_jobs", -1)),
        "verbose": -1,
    }
    if problem_type == "classification":
        model = lgb.LGBMClassifier(**common_kwargs)
    else:
        model = lgb.LGBMRegressor(**common_kwargs)

    fit_callbacks = []
    if hp.get("early_stopping_rounds"):
        fit_callbacks.append(lgb.early_stopping(int(hp["early_stopping_rounds"]), verbose=False))

    model.fit(
        data["X_train"],
        data["y_train"],
        eval_set=[(data["X_val"], data["y_val"])],
        callbacks=fit_callbacks or None,
    )
    preds = model.predict(data["X_val"])
    model_path = final_dir / "model.txt"
    model.booster_.save_model(str(model_path))
    return preds, model_path, n_estimators


def _fit_catboost(
    data: dict[str, Any],
    hp: dict[str, Any],
    seed: int,
    final_dir: Path,
) -> tuple[Any, Path, int]:
    import numpy as np
    from catboost import CatBoostClassifier, CatBoostRegressor

    problem_type = data["problem_type"]
    iterations = int(hp.get("iterations", hp.get("n_estimators", 200)))
    common_kwargs: dict[str, Any] = {
        "iterations": iterations,
        "depth": int(hp.get("depth", hp.get("max_depth", 6))),
        "learning_rate": float(hp.get("learning_rate", 0.05)),
        "random_seed": seed,
        "verbose": False,
        "allow_writing_files": False,
    }
    if problem_type == "classification":
        model = CatBoostClassifier(**common_kwargs)
    else:
        model = CatBoostRegressor(**common_kwargs)

    model.fit(
        data["X_train"],
        data["y_train"],
        eval_set=(data["X_val"], data["y_val"]),
        early_stopping_rounds=int(hp["early_stopping_rounds"]) if hp.get("early_stopping_rounds") else None,
        verbose=False,
    )
    preds = np.asarray(model.predict(data["X_val"])).reshape(-1)
    model_path = final_dir / "model.cbm"
    model.save_model(str(model_path))
    return preds, model_path, iterations


def _fit_sklearn(
    data: dict[str, Any],
    hp: dict[str, Any],
    seed: int,
    final_dir: Path,
) -> tuple[Any, Path, int]:
    import joblib
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    problem_type = data["problem_type"]
    estimator_name = str(hp.get("estimator", "hist_gradient_boosting")).strip().lower()
    n_estimators = int(hp.get("n_estimators", 200))

    if problem_type == "classification":
        if estimator_name == "random_forest":
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=hp.get("max_depth"),
                random_state=seed,
                n_jobs=-1,
            )
        elif estimator_name == "extra_trees":
            model = ExtraTreesClassifier(
                n_estimators=n_estimators,
                max_depth=hp.get("max_depth"),
                random_state=seed,
                n_jobs=-1,
            )
        elif estimator_name in ("linear", "logistic_regression"):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=int(hp.get("max_iter", 500)), random_state=seed),
            )
        else:
            model = HistGradientBoostingClassifier(
                max_iter=n_estimators,
                learning_rate=float(hp.get("learning_rate", 0.05)),
                max_depth=hp.get("max_depth"),
                random_state=seed,
            )
    else:
        if estimator_name == "random_forest":
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=hp.get("max_depth"),
                random_state=seed,
                n_jobs=-1,
            )
        elif estimator_name == "extra_trees":
            model = ExtraTreesRegressor(
                n_estimators=n_estimators,
                max_depth=hp.get("max_depth"),
                random_state=seed,
                n_jobs=-1,
            )
        elif estimator_name in ("linear", "ridge"):
            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=float(hp.get("alpha", 1.0)), random_state=seed),
            )
        else:
            model = HistGradientBoostingRegressor(
                max_iter=n_estimators,
                learning_rate=float(hp.get("learning_rate", 0.05)),
                max_depth=hp.get("max_depth"),
                random_state=seed,
            )

    model.fit(data["X_train"], data["y_train"])
    preds = model.predict(data["X_val"])
    model_path = final_dir / "model.joblib"
    joblib.dump(model, model_path)
    return preds, model_path, n_estimators


def _fit_pytorch_mlp(
    data: dict[str, Any],
    hp: dict[str, Any],
    seed: int,
    final_dir: Path,
    cb: TrainCallbacks,
) -> tuple[Any, Path, int, bool]:
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_np = data["X_train"]
    X_val_np = data["X_val"]
    mean = X_train_np.mean(axis=0, keepdims=True)
    std = X_train_np.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train_norm = (X_train_np - mean) / std
    X_val_norm = (X_val_np - mean) / std

    problem_type = data["problem_type"]
    in_dim = X_train_norm.shape[1]
    out_dim = int(data["num_classes"]) if problem_type == "classification" else 1
    hidden_dims = hp.get("hidden_dims", [128, 64])
    if isinstance(hidden_dims, int):
        hidden_dims = [hidden_dims]
    dropout = float(hp.get("dropout", 0.1))
    epochs = int(hp.get("epochs", 25))
    batch_size = int(hp.get("batch_size", 64))
    lr = float(hp.get("learning_rate", 1e-3))
    weight_decay = float(hp.get("weight_decay", 1e-4))

    layers: list[nn.Module] = []
    prev_dim = in_dim
    for h in hidden_dims:
        h_int = int(h)
        layers.append(nn.Linear(prev_dim, h_int))
        layers.append(nn.LayerNorm(h_int))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev_dim = h_int
    layers.append(nn.Linear(prev_dim, out_dim))
    model = nn.Sequential(*layers).to(device)

    y_train_t = (
        torch.tensor(data["y_train"], dtype=torch.long)
        if problem_type == "classification"
        else torch.tensor(data["y_train"], dtype=torch.float32).unsqueeze(-1)
    )
    y_val_t = (
        torch.tensor(data["y_val"], dtype=torch.long)
        if problem_type == "classification"
        else torch.tensor(data["y_val"], dtype=torch.float32).unsqueeze(-1)
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_norm, dtype=torch.float32), y_train_t),
        batch_size=min(batch_size, max(1, len(X_train_norm))),
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val_norm, dtype=torch.float32, device=device)
    y_val_dev = y_val_t.to(device)

    criterion: nn.Module = nn.CrossEntropyLoss() if problem_type == "classification" else nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    completed_epochs = 0
    preempted = False

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = float(criterion(val_out, y_val_dev).item())
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        completed_epochs = epoch
        cb.report_step(
            epoch,
            epochs,
            loss=round(train_loss, 6),
            metrics={"val_loss": round(val_loss, 6), "best_val_loss": round(best_val_loss, 6)},
        )

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        if problem_type == "classification":
            preds = val_logits.argmax(dim=-1).cpu().numpy()
        else:
            preds = val_logits.squeeze(-1).cpu().numpy()

    model_path = final_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "hidden_dims": [int(h) for h in hidden_dims],
            "dropout": dropout,
            "problem_type": problem_type,
            "feature_mean": mean.reshape(-1).tolist(),
            "feature_std": std.reshape(-1).tolist(),
            "feature_cols": data["feature_cols"],
            "label_classes": data["label_classes"],
        },
        model_path,
    )
    return preds, model_path, completed_epochs, preempted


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

    pkg_map = {
        "xgboost": "xgboost",
        "lightgbm": "lightgbm",
        "catboost": "catboost",
        "sklearn": "sklearn",
        "pytorch_mlp": "torch",
    }
    needed = pkg_map[cfg.task_type]
    try:
        __import__(needed)
    except ImportError:
        raise missing_dep_error(needed, "tabular") from None

    if not cfg.dataset_path:
        raise ValueError("dataset_path is required for tabular engine")

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    hp = dict(cfg.hyperparams or {})
    target_col = str(hp.get("target_col", "target"))
    problem_type = str(hp.get("problem_type", "classification"))
    val_ratio = float(hp.get("val_ratio", 0.2))
    seed = int(hp.get("seed", cfg.seed))

    df = _load_dataframe(cfg.dataset_path)
    data = _preprocess_dataframe(df, target_col=target_col, problem_type=problem_type, val_ratio=val_ratio, seed=seed)

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    preempted = False
    if cfg.task_type == "xgboost":
        preds, model_path, final_step = _fit_xgboost(data, hp, seed, final_dir)
    elif cfg.task_type == "lightgbm":
        preds, model_path, final_step = _fit_lightgbm(data, hp, seed, final_dir)
    elif cfg.task_type == "catboost":
        preds, model_path, final_step = _fit_catboost(data, hp, seed, final_dir)
    elif cfg.task_type == "sklearn":
        preds, model_path, final_step = _fit_sklearn(data, hp, seed, final_dir)
    else:
        preds, model_path, final_step, preempted = _fit_pytorch_mlp(data, hp, seed, final_dir, cb)

    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    train_rows = int(len(data["X_train"]))
    val_rows = int(len(data["X_val"]))
    rows_per_sec = round(train_rows / elapsed_sec, 2)

    val_metrics = _compute_metrics(data["y_val"], preds, data["problem_type"], data["num_classes"])
    metrics: dict[str, Any] = {
        "task_type": cfg.task_type,
        "dataset_path": cfg.dataset_path,
        "target_col": target_col,
        "problem_type": data["problem_type"],
        "train_samples": train_rows,
        "val_samples": val_rows,
        "num_features": len(data["feature_cols"]),
        "elapsed_sec": round(elapsed_sec, 4),
        "rows_per_sec": rows_per_sec,
        **val_metrics,
    }
    if data["problem_type"] == "classification":
        metrics["num_classes"] = data["num_classes"]

    preprocess_meta = {
        "feature_cols": data["feature_cols"],
        "numeric_cols": data["numeric_cols"],
        "categorical_cols": data["categorical_cols"],
        "numeric_medians": data["numeric_medians"],
        "category_maps": data["category_maps"],
        "label_classes": data["label_classes"],
        "target_col": target_col,
        "problem_type": data["problem_type"],
    }
    meta_path = atomic_write_json(final_dir / "preprocess_meta.json", preprocess_meta)
    atomic_write_json(out_dir / "metrics.json", metrics)

    cb.report_step(final_step, final_step, metrics=metrics)
    cb.save_checkpoint(final_dir, final_step, metrics)
    cb.log_metrics(metrics)

    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=final_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path), str(meta_path)],
        throughput=rows_per_sec,
        throughput_unit="rows/sec",
    )
