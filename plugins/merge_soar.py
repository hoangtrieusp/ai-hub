from __future__ import annotations

import argparse
import math
from pathlib import Path


def _trim_and_orthogonalize(tensors: list, weights: list[float], trim_density: float):
    import torch

    base_t = tensors[0].float()
    acc = base_t * weights[0]
    flat_basis = [base_t.reshape(-1)]

    for idx in range(1, len(tensors)):
        t = tensors[idx].float()
        if trim_density == 0.0:
            t = torch.zeros_like(t)
        elif trim_density < 1.0:
            flat_abs = t.abs().reshape(-1)
            if flat_abs.numel() > 1_000_000:
                step_s = max(1, flat_abs.numel() // 1_000_000)
                flat_abs = flat_abs[::step_s]
            thresh = torch.quantile(flat_abs, 1.0 - trim_density)
            t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))

        vec = t.reshape(-1).clone()
        for b in flat_basis:
            denom = torch.dot(b, b)
            if denom > 1e-8:
                vec = vec - (torch.dot(vec, b) / denom) * b
        flat_basis.append(vec)
        acc = acc + vec.reshape(t.shape) * weights[idx]
    return acc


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
    if not math.isfinite(trim_density) or not (0.0 <= trim_density <= 1.0):
        raise ValueError("trim_density must be a finite value in [0.0, 1.0]")
    w = weights if weights is not None else [1.0 / len(adapter_paths)] * len(adapter_paths)
    if len(w) != len(adapter_paths):
        raise ValueError(f"weights length ({len(w)}) must match adapter_paths ({len(adapter_paths)})")
    if not all(math.isfinite(x) for x in w):
        raise ValueError("all weights must be finite")
    if abs(sum(w)) < 1e-12:
        raise ValueError("sum of weights must be non-zero")

    loaded = [load_file(str(p)) for p in adapter_paths]
    keys = list(loaded[0].keys())
    key_set = set(keys)
    for idx, sd in enumerate(loaded[1:], start=1):
        if set(sd.keys()) != key_set:
            raise ValueError(f"Adapter {adapter_paths[idx]} keys do not match {adapter_paths[0]}")
        for k in keys:
            if sd[k].shape != loaded[0][k].shape:
                raise ValueError(f"Shape mismatch on key {k}: {sd[k].shape} != {loaded[0][k].shape}")

    merged: dict[str, torch.Tensor] = {}
    handled: set[str] = set()

    for k in keys:
        if k in handled:
            continue
        if ".lora_A." in k:
            b_key = k.replace(".lora_A.", ".lora_B.")
            if b_key in key_set and loaded[0][k].ndim == 2 and loaded[0][b_key].ndim == 2:
                rank = loaded[0][k].shape[0]
                deltas = [sd[b_key].float() @ sd[k].float() for sd in loaded]
                merged_delta = _trim_and_orthogonalize(deltas, w, trim_density)
                u, s, vh = torch.linalg.svd(merged_delta, full_matrices=False)
                r_eff = min(rank, s.shape[0])
                sqrt_s = torch.sqrt(torch.clamp(s[:r_eff], min=0.0))
                b_new = torch.zeros_like(loaded[0][b_key], dtype=torch.float32)
                a_new = torch.zeros_like(loaded[0][k], dtype=torch.float32)
                b_new[:, :r_eff] = u[:, :r_eff] * sqrt_s.unsqueeze(0)
                a_new[:r_eff, :] = sqrt_s.unsqueeze(1) * vh[:r_eff, :]
                merged[b_key] = b_new.to(loaded[0][b_key].dtype).contiguous()
                merged[k] = a_new.to(loaded[0][k].dtype).contiguous()
                handled.add(k)
                handled.add(b_key)
                continue

        if ".lora_B." in k and k.replace(".lora_B.", ".lora_A.") in key_set:
            continue

        if not loaded[0][k].is_floating_point() or loaded[0][k].numel() == 0:
            merged[k] = loaded[0][k].clone().contiguous()
            handled.add(k)
            continue

        acc = _trim_and_orthogonalize([sd[k] for sd in loaded], w, trim_density)
        merged[k] = acc.to(loaded[0][k].dtype).contiguous()
        handled.add(k)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(output_path))
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Orthogonal SOAR adapter merge")
    parser.add_argument("--adapters", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--trim-density", type=float, default=0.8)
    args = parser.parse_args()
    out = orthogonal_merge_safetensors(args.adapters, args.output, weights=args.weights, trim_density=args.trim_density)
    print(str(out))
