# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path


def _load_lora_scale(adapter_path: Path) -> float:
    """Read LoRA scaling (lora_alpha / r, or lora_alpha / sqrt(r) for rsLoRA) from adapter_config.json when present."""
    cfg_path = Path(adapter_path).parent / "adapter_config.json"
    if not cfg_path.is_file():
        return 1.0
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read adapter_config.json at {cfg_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"adapter_config.json at {cfg_path} must be a JSON object")

    lora_alpha = raw.get("lora_alpha")
    r = raw.get("r")
    if lora_alpha is None or r is None:
        return 1.0
    if isinstance(lora_alpha, bool) or not isinstance(lora_alpha, (int, float)) or not math.isfinite(lora_alpha):
        raise ValueError(f"Invalid lora_alpha in {cfg_path}: {lora_alpha!r}")
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0:
        raise ValueError(f"Invalid r in {cfg_path}: {r!r}")

    use_rslora = bool(raw.get("use_rslora", False))
    denom = math.sqrt(float(r)) if use_rslora else float(r)
    scale = float(lora_alpha) / denom
    if not math.isfinite(scale):
        raise ValueError(f"Non-finite LoRA scale computed from {cfg_path}")
    return scale


def _tensor_digest(t) -> bytes:
    """Compute an order-independent deterministic digest of a float32 tensor."""
    import torch

    # Normalize -0.0 to +0.0 so signed zero differences never affect tie-breaking.
    norm_t = (t.detach().to(device="cpu", dtype=torch.float32) + 0.0).contiguous()
    nbytes = norm_t.numel() * 4
    if hasattr(norm_t, "untyped_storage"):
        raw = bytes(norm_t.untyped_storage())[:nbytes]
    else:
        raw = bytes(norm_t.view(torch.uint8).reshape(-1).tolist())
    return hashlib.blake2b(raw, digest_size=16).digest()


def _trim_tensor(t, trim_density: float):
    import torch

    if trim_density >= 1.0:
        return t
    if trim_density <= 0.0:
        return torch.zeros_like(t)
    flat_abs = t.abs().reshape(-1)
    if flat_abs.numel() == 0:
        return t
    if flat_abs.numel() > 1_000_000:
        step_s = max(1, flat_abs.numel() // 1_000_000)
        flat_abs = flat_abs[::step_s]
    thresh = torch.quantile(flat_abs, 1.0 - trim_density)
    return torch.where(t.abs() >= thresh, t, torch.zeros_like(t))


def _trim_and_orthogonalize(tensors: list, weights: list[float], trim_density: float):
    import torch

    if not tensors:
        raise ValueError("tensors must not be empty")
    if isinstance(trim_density, bool) or not isinstance(trim_density, (int, float)) or not math.isfinite(trim_density) or not (0.0 <= trim_density <= 1.0):
        raise ValueError("trim_density must be a finite number in [0.0, 1.0]")
    if len(weights) != len(tensors):
        raise ValueError(f"weights length ({len(weights)}) must match tensors ({len(tensors)})")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in weights):
        raise ValueError("all weights must be finite numbers")

    acc = torch.zeros_like(tensors[0].float())
    prepared: list[tuple[tuple[float, float, float, int, bytes], torch.Tensor, float]] = []

    for idx in range(len(tensors)):
        w_val = float(weights[idx])
        if abs(w_val) < 1e-12:
            continue
        t = tensors[idx].float()
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite tensor detected in adapter index {idx}")
        # Apply TIES/DARE magnitude trimming symmetrically across all active adapters for 0 < trim_density < 1.
        if 0.0 < trim_density < 1.0:
            t = _trim_tensor(t, trim_density)
        raw_norm = float(torch.linalg.vector_norm(t.reshape(-1)).item())
        if not math.isfinite(raw_norm):
            raise ValueError(f"Non-finite norm detected in adapter index {idx}")
        weighted_norm = raw_norm * abs(w_val)
        sort_key = (-weighted_norm, -raw_norm, -abs(w_val), -(1 if w_val >= 0.0 else 0), _tensor_digest(t))
        prepared.append((sort_key, t, w_val))

    # Canonical sort ensures orthogonalization and trim_density==0.0 anchor selection are strictly order-independent.
    prepared.sort(key=lambda item: item[0])

    flat_basis: list = []
    for pos, (_, t, w_val) in enumerate(prepared):
        if trim_density == 0.0 and flat_basis:
            t = torch.zeros_like(t)

        vec = t.reshape(-1).clone()
        orig_norm = torch.linalg.vector_norm(vec)
        # 2-pass Modified Gram-Schmidt (DGKS re-orthogonalization) to prevent float32 loss of orthogonality.
        for _ in range(2):
            for b in flat_basis:
                vec = vec - torch.dot(vec, b) * b
        norm = torch.linalg.vector_norm(vec)
        if not torch.isfinite(norm):
            raise ValueError(f"Non-finite orthogonalized norm in sorted adapter position {pos}")
        if pos + 1 < len(prepared) and norm > max(1e-12, 1e-5 * orig_norm.item()):
            flat_basis.append(vec / norm)
        acc = acc + vec.reshape(t.shape) * w_val
    if not torch.isfinite(acc).all():
        raise ValueError("Non-finite accumulated tensor after orthogonal merge")
    return acc


def _lora_b_key(k: str) -> str | None:
    new_k, n = re.subn(r"(^|\.)lora_A($|\.)", r"\1lora_B\2", k, count=1)
    if n:
        return new_k
    new_k, n = re.subn(r"(^|\.)lora_embedding_A($|\.)", r"\1lora_embedding_B\2", k, count=1)
    return new_k if n else None


def _lora_a_key(k: str) -> str | None:
    new_k, n = re.subn(r"(^|\.)lora_B($|\.)", r"\1lora_A\2", k, count=1)
    if n:
        return new_k
    new_k, n = re.subn(r"(^|\.)lora_embedding_B($|\.)", r"\1lora_embedding_A\2", k, count=1)
    return new_k if n else None


def orthogonal_merge_safetensors(
    adapter_paths: list[Path],
    output_path: Path,
    weights: list[float] | None = None,
    trim_density: float = 0.8,
) -> Path:
    import torch
    from safetensors.torch import load_file, save_file

    if not adapter_paths:
        raise ValueError("adapter_paths must not be empty")
    if isinstance(trim_density, bool) or not isinstance(trim_density, (int, float)) or not math.isfinite(trim_density) or not (0.0 <= trim_density <= 1.0):
        raise ValueError("trim_density must be a finite value in [0.0, 1.0]")
    w = weights if weights is not None else [1.0 / len(adapter_paths)] * len(adapter_paths)
    if len(w) != len(adapter_paths):
        raise ValueError(f"weights length ({len(w)}) must match adapter_paths ({len(adapter_paths)})")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in w):
        raise ValueError("all weights must be finite numbers")
    if not any(abs(x) >= 1e-12 for x in w):
        raise ValueError("at least one weight must be non-zero")

    lora_scales = [_load_lora_scale(Path(p)) for p in adapter_paths]
    loaded = [load_file(str(p)) for p in adapter_paths]
    keys = sorted(loaded[0].keys())
    key_set = set(keys)
    for idx, sd in enumerate(loaded[1:], start=1):
        if set(sd.keys()) != key_set:
            raise ValueError(f"Adapter {adapter_paths[idx]} keys do not match {adapter_paths[0]}")
        for k in keys:
            if sd[k].shape != loaded[0][k].shape:
                raise ValueError(f"Shape mismatch on key {k}: {sd[k].shape} != {loaded[0][k].shape}")
            if sd[k].is_floating_point() != loaded[0][k].is_floating_point():
                raise ValueError(
                    f"Floating/non-floating dtype mismatch on key {k}: "
                    f"{sd[k].dtype} (adapter {adapter_paths[idx]}) vs {loaded[0][k].dtype} (adapter {adapter_paths[0]})"
                )
            if sd[k].dtype != loaded[0][k].dtype:
                print(
                    f"[merge_soar] Warning: dtype mismatch on key {k}: {sd[k].dtype} (adapter {adapter_paths[idx]}) != {loaded[0][k].dtype} (adapter {adapter_paths[0]})",
                    file=sys.stderr,
                    flush=True,
                )

    merged: dict[str, torch.Tensor] = {}
    handled: set[str] = set()

    for k in keys:
        if k in handled:
            continue
        b_key = _lora_b_key(k)
        if (
            b_key
            and b_key in key_set
            and loaded[0][k].ndim == 2
            and loaded[0][b_key].ndim == 2
            and loaded[0][b_key].shape[1] == loaded[0][k].shape[0]
            and loaded[0][k].is_floating_point()
            and loaded[0][b_key].is_floating_point()
            and loaded[0][k].numel() > 0
            and loaded[0][b_key].numel() > 0
        ):
            rank = loaded[0][k].shape[0]
            deltas = [
                (sd[b_key].float() @ sd[k].float()) * lora_scales[i]
                for i, sd in enumerate(loaded)
            ]
            merged_delta = _trim_and_orthogonalize(deltas, w, trim_density)
            b_new = torch.zeros_like(loaded[0][b_key], dtype=torch.float32)
            a_new = torch.zeros_like(loaded[0][k], dtype=torch.float32)
            if torch.any(merged_delta != 0):
                try:
                    u, s, vh = torch.linalg.svd(merged_delta, full_matrices=False)
                except torch.linalg.LinAlgError:
                    u, s, vh = torch.linalg.svd(merged_delta.double(), full_matrices=False)
                    u, s, vh = u.float(), s.float(), vh.float()
                r_eff = min(rank, s.shape[0])
                sqrt_s = torch.sqrt(torch.clamp(s[:r_eff], min=0.0))
                b_new[:, :r_eff] = u[:, :r_eff] * sqrt_s.unsqueeze(0)
                a_new[:r_eff, :] = sqrt_s.unsqueeze(1) * vh[:r_eff, :]
            out_b = b_new.to(loaded[0][b_key].dtype).contiguous()
            out_a = a_new.to(loaded[0][k].dtype).contiguous()
            if not torch.isfinite(out_b).all():
                raise ValueError(f"Non-finite merged tensor after cast on key {b_key} (dtype={out_b.dtype})")
            if not torch.isfinite(out_a).all():
                raise ValueError(f"Non-finite merged tensor after cast on key {k} (dtype={out_a.dtype})")
            merged[b_key] = out_b
            merged[k] = out_a
            handled.add(k)
            handled.add(b_key)
            continue

        a_key = _lora_a_key(k)
        if (
            a_key
            and a_key in key_set
            and loaded[0][k].ndim == 2
            and loaded[0][a_key].ndim == 2
            and loaded[0][k].shape[1] == loaded[0][a_key].shape[0]
            and loaded[0][k].is_floating_point()
            and loaded[0][a_key].is_floating_point()
            and loaded[0][k].numel() > 0
            and loaded[0][a_key].numel() > 0
        ):
            continue

        if not loaded[0][k].is_floating_point() or loaded[0][k].numel() == 0:
            merged[k] = loaded[0][k].clone().contiguous()
            handled.add(k)
            continue

        acc = _trim_and_orthogonalize([sd[k] for sd in loaded], w, trim_density)
        out_t = acc.to(loaded[0][k].dtype).contiguous()
        if not torch.isfinite(out_t).all():
            raise ValueError(f"Non-finite merged tensor after cast on key {k} (dtype={out_t.dtype})")
        merged[k] = out_t
        handled.add(k)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, suffix=".safetensors.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(merged, str(tmp_path))
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orthogonal SOAR adapter merge")
    parser.add_argument("--adapters", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--trim-density", type=float, default=0.8)
    args = parser.parse_args()
    out = orthogonal_merge_safetensors(args.adapters, args.output, weights=args.weights, trim_density=args.trim_density)
    print(str(out))
