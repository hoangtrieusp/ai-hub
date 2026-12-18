# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Graph Neural Network (PyG) and Reinforcement Learning (Stable-Baselines3) engine."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from engines.base import EngineSpec, TrainCallbacks, TrainResult, atomic_write_json, missing_dep_error

SUPPORTED_TASKS: tuple[str, ...] = (
    "pyg_node_cls",
    "pyg_link_pred",
    "pyg_graph_cls",
    "sb3_ppo",
    "sb3_sac",
    "sb3_dqn",
)


def _normalize_spec(spec: EngineSpec | dict[str, Any]) -> EngineSpec:
    return spec if isinstance(spec, EngineSpec) else EngineSpec.from_dict(spec)


def validate_config(spec: EngineSpec) -> None:
    if spec.task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type {spec.task_type!r} for graph_rl engine")


def _binary_roc_auc(y_true: Any, y_score: Any) -> float:
    """Compute ROC-AUC using Mann-Whitney U rank statistic (zero sklearn dependency)."""
    import numpy as np

    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(ys) + 1, dtype=np.float64)
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(auc), 6)


def _build_two_layer_gnn(
    arch: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    dropout: float,
    heads: int,
    graph_level: bool = False,
) -> Any:
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

    use_gat = arch.strip().lower() == "gat"

    class _TwoLayerGNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dropout = dropout
            self.graph_level = graph_level
            if use_gat:
                self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
                conv2_in = hidden_channels * heads
                self.conv2 = GATConv(conv2_in, hidden_channels if graph_level else out_channels, heads=1, concat=False)
            else:
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, hidden_channels if graph_level else out_channels)
            self.head = nn.Linear(hidden_channels, out_channels) if graph_level else None

        def encode(self, x: Any, edge_index: Any) -> Any:
            h = self.conv1(x, edge_index)
            h = F.elu(h) if use_gat else F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            return self.conv2(h, edge_index)

        def forward(self, x: Any, edge_index: Any, batch: Any = None) -> Any:
            h = self.encode(x, edge_index)
            if self.graph_level and self.head is not None:
                pooled = global_mean_pool(h, batch)
                return self.head(F.relu(pooled))
            return h

    return _TwoLayerGNN()


def _load_pyg_data(cfg: EngineSpec, hp: dict[str, Any], out_dir: Path) -> Any:
    import torch

    if cfg.dataset_path:
        path = Path(cfg.dataset_path)
        if path.is_file() and path.suffix.lower() == ".pt":
            return torch.load(path, weights_only=False)

    cache_root = str(Path(cfg.dataset_path) if cfg.dataset_path else (out_dir / "pyg_data"))
    if cfg.task_type == "pyg_graph_cls":
        from torch_geometric.datasets import TUDataset

        ds_name = str(hp.get("dataset_name", "MUTAG"))
        return TUDataset(root=cache_root, name=ds_name)

    from torch_geometric.datasets import Planetoid

    ds_name = str(hp.get("dataset_name", "Cora"))
    return Planetoid(root=cache_root, name=ds_name)[0]


def _train_pyg_node_cls(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn.functional as F

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 100))
    hidden = int(hp.get("hidden_channels", 64))
    lr = float(hp.get("learning_rate", 1e-2))
    weight_decay = float(hp.get("weight_decay", 5e-4))
    dropout = float(hp.get("dropout", 0.5))
    arch = str(hp.get("arch", "gcn"))
    heads = int(hp.get("heads", 4))

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = _load_pyg_data(cfg, hp, out_dir).to(device)

    num_nodes = int(data.num_nodes)
    if not hasattr(data, "train_mask") or data.train_mask is None:
        perm = torch.randperm(num_nodes, device=device)
        n_train = max(1, int(0.6 * num_nodes))
        n_val = max(1, int(0.2 * num_nodes))
        data.train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        data.val_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        data.train_mask[perm[:n_train]] = True
        data.val_mask[perm[n_train : n_train + n_val]] = True

    in_channels = int(data.x.size(-1))
    num_classes = int(data.y.max().item()) + 1
    model = _build_two_layer_gnn(arch, in_channels, hidden, num_classes, dropout, heads, graph_level=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    t0 = time.monotonic()
    best_val_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    completed_epochs = 0
    preempted = False
    last_train_acc = 0.0
    last_val_acc = 0.0
    last_loss = 0.0

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            preds = logits.argmax(dim=-1)
            train_acc = float((preds[data.train_mask] == data.y[data.train_mask]).float().mean().item())
            val_mask = data.val_mask if hasattr(data, "val_mask") and data.val_mask is not None else ~data.train_mask
            val_acc = float((preds[val_mask] == data.y[val_mask]).float().mean().item())

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        last_loss = float(loss.item())
        last_train_acc = train_acc
        last_val_acc = val_acc
        completed_epochs = epoch
        if epoch == 1 or epoch % max(1, int(hp.get("logging_steps", 10))) == 0 or epoch == epochs:
            cb.report_step(
                epoch,
                epochs,
                loss=round(last_loss, 6),
                metrics={"train_acc": round(train_acc, 6), "val_acc": round(val_acc, 6), "best_val_acc": round(best_val_acc, 6)},
            )

    model_path = final_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "arch": arch,
            "in_channels": in_channels,
            "hidden_channels": hidden,
            "num_classes": num_classes,
        },
        model_path,
    )
    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    metrics = {
        "task_type": cfg.task_type,
        "arch": arch,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "train_acc": round(last_train_acc, 6),
        "val_acc": round(last_val_acc, 6),
        "best_val_acc": round(best_val_acc, 6),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
        throughput=round(completed_epochs / elapsed_sec, 2),
        throughput_unit="epochs/sec",
    )


def _train_pyg_link_pred(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn.functional as F
    from torch_geometric.transforms import RandomLinkSplit
    from torch_geometric.utils import negative_sampling

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 100))
    hidden = int(hp.get("hidden_channels", 64))
    out_dim = int(hp.get("out_channels", 32))
    lr = float(hp.get("learning_rate", 1e-2))
    dropout = float(hp.get("dropout", 0.2))
    arch = str(hp.get("arch", "gcn"))
    heads = int(hp.get("heads", 4))

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_data = _load_pyg_data(cfg, hp, out_dir)
    splitter = RandomLinkSplit(
        num_val=float(hp.get("val_ratio", 0.1)),
        num_test=float(hp.get("test_ratio", 0.1)),
        is_undirected=True,
        add_negative_train_samples=False,
    )
    train_data, val_data, _ = splitter(raw_data)
    train_data = train_data.to(device)
    val_data = val_data.to(device)

    in_channels = int(train_data.x.size(-1))
    model = _build_two_layer_gnn(arch, in_channels, hidden, out_dim, dropout, heads, graph_level=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(hp.get("weight_decay", 1e-4)))

    def _decode(z: Any, edge_label_index: Any) -> Any:
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)

    t0 = time.monotonic()
    best_val_auc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    last_val_auc = 0.5

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        z = model(train_data.x, train_data.edge_index)
        neg_edge_index = negative_sampling(
            edge_index=train_data.edge_index,
            num_nodes=train_data.num_nodes,
            num_neg_samples=train_data.edge_label_index.size(1),
        )
        edge_label_index = torch.cat([train_data.edge_label_index, neg_edge_index], dim=-1)
        edge_label = torch.cat(
            [
                torch.ones(train_data.edge_label_index.size(1), device=device),
                torch.zeros(neg_edge_index.size(1), device=device),
            ],
            dim=0,
        )
        logits = _decode(z, edge_label_index)
        loss = F.binary_cross_entropy_with_logits(logits, edge_label)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z_val = model(val_data.x, val_data.edge_index)
            val_scores = torch.sigmoid(_decode(z_val, val_data.edge_label_index)).cpu().numpy()
            val_labels = val_data.edge_label.cpu().numpy()
            val_auc = _binary_roc_auc(val_labels, val_scores)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        last_loss = float(loss.item())
        last_val_auc = val_auc
        completed_epochs = epoch
        if epoch == 1 or epoch % max(1, int(hp.get("logging_steps", 10))) == 0 or epoch == epochs:
            cb.report_step(
                epoch,
                epochs,
                loss=round(last_loss, 6),
                metrics={"val_auc": val_auc, "best_val_auc": best_val_auc},
            )

    model_path = final_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "arch": arch,
            "in_channels": in_channels,
            "hidden_channels": hidden,
            "out_channels": out_dim,
        },
        model_path,
    )
    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    metrics = {
        "task_type": cfg.task_type,
        "arch": arch,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "val_auc": last_val_auc,
        "best_val_auc": best_val_auc,
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
        throughput=round(completed_epochs / elapsed_sec, 2),
        throughput_unit="epochs/sec",
    )


def _train_pyg_graph_cls(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import torch
    import torch.nn.functional as F
    from torch_geometric.loader import DataLoader

    hp = dict(cfg.hyperparams or {})
    epochs = int(hp.get("epochs", 50))
    batch_size = int(hp.get("batch_size", 32))
    hidden = int(hp.get("hidden_channels", 64))
    lr = float(hp.get("learning_rate", 1e-2))
    dropout = float(hp.get("dropout", 0.3))
    val_ratio = float(hp.get("val_ratio", 0.2))
    arch = str(hp.get("arch", "gcn"))
    heads = int(hp.get("heads", 4))

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = _load_pyg_data(cfg, hp, out_dir)
    if len(dataset) < 2:
        raise ValueError("pyg_graph_cls requires a dataset with at least 2 graphs")

    perm = torch.randperm(len(dataset)).tolist()
    val_size = max(1, min(len(dataset) - 1, int(round(len(dataset) * val_ratio))))
    val_ds = [dataset[i] for i in perm[:val_size]]
    train_ds = [dataset[i] for i in perm[val_size:]]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    sample = train_ds[0]
    in_channels = int(sample.x.size(-1))
    num_classes = int(getattr(dataset, "num_classes", max(int(g.y.max().item()) for g in dataset) + 1))

    model = _build_two_layer_gnn(arch, in_channels, hidden, num_classes, dropout, heads, graph_level=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(hp.get("weight_decay", 5e-4)))

    t0 = time.monotonic()
    best_val_acc = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    completed_epochs = 0
    preempted = False
    last_loss = 0.0
    last_train_acc = 0.0
    last_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        if cb.should_stop():
            preempted = True
            break
        model.train()
        loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.x, batch.edge_index, batch.batch)
            y = batch.y.view(-1)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            bs = int(y.size(0))
            loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=-1) == y).sum().item())
            train_total += bs

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index, batch.batch)
                y = batch.y.view(-1)
                val_correct += int((logits.argmax(dim=-1) == y).sum().item())
                val_total += int(y.size(0))

        train_loss = loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_acc = val_correct / max(1, val_total)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        last_loss = train_loss
        last_train_acc = train_acc
        last_val_acc = val_acc
        completed_epochs = epoch
        if epoch == 1 or epoch % max(1, int(hp.get("logging_steps", 5))) == 0 or epoch == epochs:
            cb.report_step(
                epoch,
                epochs,
                loss=round(last_loss, 6),
                metrics={"train_acc": round(train_acc, 6), "val_acc": round(val_acc, 6), "best_val_acc": round(best_val_acc, 6)},
            )

    model_path = final_dir / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "arch": arch,
            "in_channels": in_channels,
            "hidden_channels": hidden,
            "num_classes": num_classes,
        },
        model_path,
    )
    elapsed_sec = max(time.monotonic() - t0, 1e-6)
    metrics = {
        "task_type": cfg.task_type,
        "arch": arch,
        "epochs": completed_epochs,
        "train_loss": round(last_loss, 6),
        "train_acc": round(last_train_acc, 6),
        "val_acc": round(last_val_acc, 6),
        "best_val_acc": round(best_val_acc, 6),
        "elapsed_sec": round(elapsed_sec, 4),
    }
    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, completed_epochs, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if preempted else "completed",
        final_step=completed_epochs,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_path)],
        throughput=round(completed_epochs / elapsed_sec, 2),
        throughput_unit="epochs/sec",
    )


def _train_sb3(
    cfg: EngineSpec,
    out_dir: Path,
    final_dir: Path,
    cb: TrainCallbacks,
) -> TrainResult:
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import DQN, PPO, SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    hp = dict(cfg.hyperparams or {})
    default_env = "Pendulum-v1" if cfg.task_type == "sb3_sac" else "CartPole-v1"
    env_id = str(hp.get("env_id") or cfg.model_id or default_env)
    total_timesteps = int(hp.get("total_timesteps", 5000))
    policy = str(hp.get("policy", "MlpPolicy"))
    lr = float(hp.get("learning_rate", 3e-4))
    gamma = float(hp.get("gamma", 0.99))
    log_interval = max(1, int(hp.get("logging_steps", max(100, total_timesteps // 10))))
    eval_episodes = int(hp.get("eval_episodes", 5))

    env = Monitor(gym.make(env_id))
    algo_map = {"sb3_ppo": PPO, "sb3_sac": SAC, "sb3_dqn": DQN}
    algo_cls = algo_map[cfg.task_type]

    algo_kwargs: dict[str, Any] = {
        "policy": policy,
        "env": env,
        "learning_rate": lr,
        "gamma": gamma,
        "seed": cfg.seed,
        "verbose": 0,
    }
    if hp.get("batch_size"):
        algo_kwargs["batch_size"] = int(hp["batch_size"])
    if cfg.task_type == "sb3_ppo" and hp.get("n_steps"):
        algo_kwargs["n_steps"] = int(hp["n_steps"])

    model = algo_cls(**algo_kwargs)
    stop_flag = {"preempted": False}

    class _SB3BridgeCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__(verbose=0)
            self._last_reported = 0

        def _on_step(self) -> bool:
            if cb.should_stop():
                stop_flag["preempted"] = True
                return False
            if self.num_timesteps - self._last_reported >= log_interval or self.num_timesteps >= total_timesteps:
                self._last_reported = self.num_timesteps
                ep_buf = getattr(self.model, "ep_info_buffer", None)
                ep_rewards = [float(info["r"]) for info in ep_buf if "r" in info] if ep_buf else []
                step_metrics: dict[str, Any] = {"timesteps": int(self.num_timesteps)}
                if ep_rewards:
                    step_metrics["rollout_mean_reward"] = round(float(np.mean(ep_rewards)), 4)
                cb.report_step(int(self.num_timesteps), total_timesteps, metrics=step_metrics)
            return True

    t0 = time.monotonic()
    try:
        model.learn(total_timesteps=total_timesteps, callback=_SB3BridgeCallback(), progress_bar=False)
    finally:
        env.close()
    elapsed_sec = max(time.monotonic() - t0, 1e-6)

    # Deterministic evaluation rollout
    eval_rewards: list[float] = []
    if not stop_flag["preempted"] and eval_episodes > 0:
        eval_env = gym.make(env_id)
        try:
            for ep in range(eval_episodes):
                obs, _ = eval_env.reset(seed=cfg.seed + ep)
                done = False
                ep_ret = 0.0
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    ep_ret += float(reward)
                    done = bool(terminated or truncated)
                eval_rewards.append(ep_ret)
        finally:
            eval_env.close()

    model_base = final_dir / "model"
    model.save(str(model_base))
    model_zip = final_dir / "model.zip"
    final_step = int(model.num_timesteps)
    steps_per_sec = round(final_step / elapsed_sec, 2)

    metrics: dict[str, Any] = {
        "task_type": cfg.task_type,
        "env_id": env_id,
        "policy": policy,
        "total_timesteps": total_timesteps,
        "final_step": final_step,
        "elapsed_sec": round(elapsed_sec, 4),
        "steps_per_sec": steps_per_sec,
    }
    if eval_rewards:
        metrics["eval_mean_reward"] = round(float(np.mean(eval_rewards)), 4)
        metrics["eval_std_reward"] = round(float(np.std(eval_rewards)), 4)

    atomic_write_json(out_dir / "metrics.json", metrics)
    cb.save_checkpoint(final_dir, final_step, metrics)
    cb.log_metrics(metrics)
    return TrainResult(
        status="preempted" if stop_flag["preempted"] else "completed",
        final_step=final_step,
        metrics=metrics,
        checkpoint_dir=str(final_dir),
        artifact_paths=[str(model_zip if model_zip.exists() else model_base)],
        throughput=steps_per_sec,
        throughput_unit="steps/sec",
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

    is_sb3 = cfg.task_type.startswith("sb3_")
    try:
        if is_sb3:
            import gymnasium  # noqa: F401
            import stable_baselines3  # noqa: F401
        else:
            import torch  # noqa: F401
            import torch_geometric  # noqa: F401
    except ImportError as exc:
        extra = "rl" if is_sb3 else "graph"
        raise missing_dep_error(exc.name or ("stable-baselines3" if is_sb3 else "torch-geometric"), extra) from None

    if cb.should_stop():
        return TrainResult(status="preempted", final_step=0, checkpoint_dir=str(out_dir))

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if is_sb3:
        return _train_sb3(cfg, out_dir, final_dir, cb)
    if cfg.task_type == "pyg_node_cls":
        return _train_pyg_node_cls(cfg, out_dir, final_dir, cb)
    if cfg.task_type == "pyg_link_pred":
        return _train_pyg_link_pred(cfg, out_dir, final_dir, cb)
    return _train_pyg_graph_cls(cfg, out_dir, final_dir, cb)
