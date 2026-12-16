"""
CPU-Only Orthogonal LoRA Merging Plugin (DOP / SOAR-style Zero-Forgetting Merge)
Merges multiple .safetensors LoRA adapters on CPU without needing GPU VRAM.
"""

from __future__ import annotations

from pathlib import Path


def orthogonal_merge_safetensors(
    adapter_paths: list[Path],
    output_path: Path,
    weights: list[float] | None = None,
    trim_density: float = 0.8,
) -> Path:
    """
    Combines multiple LoRA safetensors via TIES-trimming + orthogonal Gram-Schmidt projection
    so new task vectors do not overwrite previously learned subspaces.
    """
    import torch
    from safetensors.torch import load_file, save_file  # type: ignore

    if not adapter_paths:
        raise ValueError("adapter_paths must not be empty")
    w = weights or [1.0 / len(adapter_paths)] * len(adapter_paths)
    loaded = [load_file(str(p)) for p in adapter_paths]
    keys = list(loaded[0].keys())
    merged: dict[str, torch.Tensor] = {}

    for k in keys:
        base_t = loaded[0][k].float()
        acc = base_t * w[0]
        flat_basis = [base_t.reshape(-1)]

        for idx in range(1, len(loaded)):
            t = loaded[idx][k].float()
            # TIES magnitude trim
            if 0.0 < trim_density < 1.0:
                thresh = torch.quantile(t.abs().reshape(-1), 1.0 - trim_density)
                t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
            # Orthogonal projection against accumulated basis (prevents catastrophic forgetting)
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
