from __future__ import annotations

import argparse
from pathlib import Path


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
    if not (0.0 <= trim_density <= 1.0):
        raise ValueError("trim_density must be in [0.0, 1.0]")
    w = weights if weights is not None else [1.0 / len(adapter_paths)] * len(adapter_paths)
    if len(w) != len(adapter_paths):
        raise ValueError(f"weights length ({len(w)}) must match adapter_paths ({len(adapter_paths)})")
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

    for k in keys:
        if not loaded[0][k].is_floating_point() or loaded[0][k].numel() == 0:
            merged[k] = loaded[0][k].clone().contiguous()
            continue

        base_t = loaded[0][k].float()
        acc = base_t * w[0]
        flat_basis = [base_t.reshape(-1)]

        for idx in range(1, len(loaded)):
            t = loaded[idx][k].float()

            if 0.0 < trim_density < 1.0:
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
            acc = acc + vec.reshape(t.shape) * w[idx]

        merged[k] = acc.to(loaded[0][k].dtype).contiguous()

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
