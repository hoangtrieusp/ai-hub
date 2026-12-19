# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Model export utilities for ai-hub: GGUF (llama.cpp / Ollama) and ONNX.

Produces validated export manifests and Ollama Modelfiles for local RTX 4060
or edge deployment without requiring heavy dependencies at import time.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_VALID_GGUF_QUANTS = frozenset({"f16", "bf16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0"})


def generate_ollama_modelfile(
    gguf_path: str | Path,
    *,
    system_prompt: str = "You are a helpful AI assistant.",
    temperature: float = 0.7,
    num_ctx: int = 4096,
) -> str:
    """Render a clean Ollama Modelfile referencing a local GGUF artifact."""
    raw_path = str(gguf_path)
    if not raw_path.strip() or any(ch in raw_path for ch in ("\r", "\n", "\x00")):
        raise ValueError("gguf_path must be non-empty and contain no control characters")
    gguf = Path(raw_path)
    if num_ctx < 256:
        raise ValueError("num_ctx must be >= 256")
    safe_sys = system_prompt.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return (
        f"FROM {gguf.as_posix()}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f'SYSTEM """{safe_sys}"""\n'
    )


def export_to_gguf(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    quantization: str = "q4_k_m",
    llama_cpp_dir: str | Path | None = None,
    write_modelfile: bool = True,
) -> dict[str, Any]:
    """Export a Hugging Face model directory to GGUF via llama.cpp converters."""
    src = Path(model_dir).resolve()
    out = Path(output_dir).resolve()
    q = quantization.strip().lower()
    if q not in _VALID_GGUF_QUANTS:
        raise ValueError(f"Unsupported GGUF quantization {q!r}; allowed: {sorted(_VALID_GGUF_QUANTS)}")
    if not src.is_dir():
        raise FileNotFoundError(f"Model directory not found: {src}")
    out.mkdir(parents=True, exist_ok=True)

    converter = None
    if llama_cpp_dir:
        cand = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
        if cand.is_file():
            converter = cand
    if converter is None:
        which_conv = shutil.which("convert_hf_to_gguf.py")
        if which_conv:
            converter = Path(which_conv)

    f16_path = out / f"{src.name}-f16.gguf"
    final_path = out / f"{src.name}-{q}.gguf"
    if converter is None:
        raise RuntimeError(
            "convert_hf_to_gguf.py not found; install llama.cpp or pass --llama-cpp-dir"
        )

    outtype = "f16" if q not in ("f16", "bf16", "q8_0") else q
    subprocess.run(
        [sys.executable, str(converter), str(src), "--outfile", str(f16_path), "--outtype", outtype],
        check=True,
        timeout=3600,
    )
    if q in ("f16", "bf16", "q8_0"):
        f16_path.replace(final_path)
    else:
        quant_bin = shutil.which("llama-quantize")
        if not quant_bin and llama_cpp_dir:
            for cand_name in ("llama-quantize", "llama-quantize.exe", "build/bin/llama-quantize"):
                c = Path(llama_cpp_dir) / cand_name
                if c.is_file():
                    quant_bin = str(c)
                    break
        if not quant_bin:
            raise RuntimeError("llama-quantize binary not found for sub-8-bit GGUF quantization")
        try:
            subprocess.run([quant_bin, str(f16_path), str(final_path), q.upper()], check=True, timeout=3600)
        finally:
            f16_path.unlink(missing_ok=True)

    modelfile_path: Path | None = None
    if write_modelfile:
        modelfile_path = out / "Modelfile"
        modelfile_path.write_text(generate_ollama_modelfile(final_path), encoding="utf-8")

    manifest = {
        "format": "gguf",
        "quantization": q,
        "source_dir": str(src),
        "artifact_path": str(final_path),
        "size_bytes": final_path.stat().st_size if final_path.is_file() else 0,
        "modelfile": str(modelfile_path) if modelfile_path else None,
    }
    (out / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_torch_to_onnx(
    model: Any,
    dummy_input: Any,
    output_path: str | Path,
    *,
    opset_version: int = 17,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    verify_ort: bool = True,
) -> dict[str, Any]:
    """Export a PyTorch module to ONNX and optionally verify with onnxruntime."""
    import torch

    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    in_names = input_names or ["input"]
    out_names = output_names or ["output"]
    torch.onnx.export(
        model,
        dummy_input,
        str(out),
        opset_version=opset_version,
        input_names=in_names,
        output_names=out_names,
        dynamic_axes={in_names[0]: {0: "batch"}, out_names[0]: {0: "batch"}},
    )
    ort_verified = False
    if verify_ort:
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            ort_verified = len(sess.get_inputs()) > 0
        except ImportError:
            ort_verified = False
    return {
        "format": "onnx",
        "opset_version": opset_version,
        "artifact_path": str(out),
        "size_bytes": out.stat().st_size if out.is_file() else 0,
        "ort_verified": ort_verified,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export ai-hub models to GGUF or generate Ollama Modelfile")
    p.add_argument("--format", choices=("gguf", "modelfile"), required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--quant", default="q4_k_m")
    p.add_argument("--llama-cpp-dir", default=None)
    args = p.parse_args(argv)

    if args.format == "modelfile":
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mf = out / "Modelfile"
        mf.write_text(generate_ollama_modelfile(args.model_dir), encoding="utf-8")
        print(json.dumps({"format": "modelfile", "modelfile": str(mf)}, indent=2))
        return 0
    res = export_to_gguf(args.model_dir, args.output_dir, quantization=args.quant, llama_cpp_dir=args.llama_cpp_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
