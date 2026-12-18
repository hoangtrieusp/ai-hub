# SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
# SPDX-License-Identifier: Apache-2.0
"""Unified lazy-loading registry for all AI-Hub model training families."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Callable

_ALL_BACKENDS: tuple[str, ...] = (
    "local_4060",
    "kaggle_t4",
    "kaggle_tpu",
    "modal_l4",
    "modal_a100",
    "molab_96g",
    "lightning_t4",
    "colab_t4",
    "colab_tpu",
    "gh_actions",
)

_GPU_BACKENDS: tuple[str, ...] = (
    "local_4060",
    "kaggle_t4",
    "modal_l4",
    "modal_a100",
    "molab_96g",
    "lightning_t4",
    "colab_t4",
)

_HIGH_VRAM_BACKENDS: tuple[str, ...] = (
    "kaggle_t4",
    "modal_l4",
    "modal_a100",
    "molab_96g",
    "lightning_t4",
    "colab_t4",
)

_VISION_BACKENDS: tuple[str, ...] = (
    "modal_l4",
    "modal_a100",
    "molab_96g",
    "colab_t4",
    "lightning_t4",
)


@dataclass(frozen=True)
class EngineEntry:
    """Metadata and lazy entrypoint specification for one registered task type."""

    task_type: str
    family: str
    modality: str
    module: str
    entrypoint: str
    execution_mode: str
    allowed_stages: tuple[str, ...]
    allowed_backends: tuple[str, ...]
    default_ckpt_type: str
    extra_group: str
    min_vram_gb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "family": self.family,
            "modality": self.modality,
            "module": self.module,
            "entrypoint": self.entrypoint,
            "execution_mode": self.execution_mode,
            "allowed_stages": list(self.allowed_stages),
            "allowed_backends": list(self.allowed_backends),
            "default_ckpt_type": self.default_ckpt_type,
            "extra_group": self.extra_group,
            "min_vram_gb": self.min_vram_gb,
        }


def _entry(
    task_type: str,
    family: str,
    modality: str,
    module: str,
    entrypoint: str = "train",
    *,
    execution_mode: str = "python",
    allowed_stages: tuple[str, ...] = ("train", "proxy_search", "eval"),
    allowed_backends: tuple[str, ...] = _GPU_BACKENDS,
    default_ckpt_type: str = "full_state",
    extra_group: str = "llm",
    min_vram_gb: float = 6.0,
) -> EngineEntry:
    return EngineEntry(
        task_type=task_type,
        family=family,
        modality=modality,
        module=module,
        entrypoint=entrypoint,
        execution_mode=execution_mode,
        allowed_stages=allowed_stages,
        allowed_backends=allowed_backends,
        default_ckpt_type=default_ckpt_type,
        extra_group=extra_group,
        min_vram_gb=min_vram_gb,
    )


REGISTRY: dict[str, EngineEntry] = {
    # LLM / Post-training
    "sft_lora": _entry(
        "sft_lora", "llm", "text", "engines.train_unsloth", "main",
        execution_mode="subprocess", default_ckpt_type="lora_only", extra_group="llm", min_vram_gb=6.0,
        allowed_backends=_GPU_BACKENDS + ("kaggle_tpu", "colab_tpu"),
    ),
    "sft_full": _entry(
        "sft_full", "llm", "text", "engines.train_trl_pref",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="llm-trl", min_vram_gb=16.0,
    ),
    "cpt": _entry(
        "cpt", "llm", "text", "engines.train_trl_pref",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="llm-trl", min_vram_gb=16.0,
    ),
    "pref_dpo": _entry(
        "pref_dpo", "llm", "text", "engines.train_trl_pref",
        default_ckpt_type="lora_only", extra_group="llm-trl", min_vram_gb=8.0,
    ),
    "pref_orpo": _entry(
        "pref_orpo", "llm", "text", "engines.train_trl_pref",
        default_ckpt_type="lora_only", extra_group="llm-trl", min_vram_gb=8.0,
    ),
    "pref_kto": _entry(
        "pref_kto", "llm", "text", "engines.train_trl_pref",
        default_ckpt_type="lora_only", extra_group="llm-trl", min_vram_gb=8.0,
    ),
    "pref_simpo": _entry(
        "pref_simpo", "llm", "text", "engines.train_trl_pref",
        default_ckpt_type="lora_only", extra_group="llm-trl", min_vram_gb=8.0,
    ),
    "rl_grpo": _entry(
        "rl_grpo", "llm_rl", "text", "engines.train_grpo",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="rl", min_vram_gb=12.0,
    ),
    "embedding": _entry(
        "embedding", "embed", "text", "engines.train_embed",
        default_ckpt_type="full_state", extra_group="embed", min_vram_gb=4.0,
    ),
    "reranker": _entry(
        "reranker", "embed", "text", "engines.train_embed",
        default_ckpt_type="full_state", extra_group="embed", min_vram_gb=4.0,
    ),
    "distill": _entry(
        "distill", "compress", "text", "engines.compress_worker",
        allowed_stages=("train", "eval"), allowed_backends=_HIGH_VRAM_BACKENDS,
        default_ckpt_type="merged", extra_group="compress", min_vram_gb=12.0,
    ),
    "prune": _entry(
        "prune", "compress", "text", "engines.compress_worker",
        allowed_stages=("train", "eval"), allowed_backends=_HIGH_VRAM_BACKENDS,
        default_ckpt_type="merged", extra_group="compress", min_vram_gb=8.0,
    ),
    "quantize": _entry(
        "quantize", "compress", "text", "engines.compress_worker",
        allowed_stages=("train", "eval"), allowed_backends=_GPU_BACKENDS,
        default_ckpt_type="gguf", extra_group="quant", min_vram_gb=6.0,
    ),
    # Vision (legacy + extended)
    "vision": _entry(
        "vision", "vision", "image", "engines.vision_worker", "main",
        execution_mode="subprocess", allowed_stages=("train", "eval", "proxy_search"),
        allowed_backends=_VISION_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=8.0,
    ),
    "vision_cls": _entry(
        "vision_cls", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=4.0,
    ),
    "vision_det": _entry(
        "vision_det", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=6.0,
    ),
    "vision_seg": _entry(
        "vision_seg", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=6.0,
    ),
    "vision_ocr": _entry(
        "vision_ocr", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=6.0,
    ),
    "vision_depth": _entry(
        "vision_depth", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=6.0,
    ),
    "vision_restore": _entry(
        "vision_restore", "vision", "image", "engines.vision_ext",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="vision", min_vram_gb=6.0,
    ),
    # VLM
    "qwen25_vl_lora": _entry(
        "qwen25_vl_lora", "vlm", "multimodal", "engines.vlm",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="vlm", min_vram_gb=12.0,
    ),
    "llava_lora": _entry(
        "llava_lora", "vlm", "multimodal", "engines.vlm",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="vlm", min_vram_gb=12.0,
    ),
    "gemma3_vl_lora": _entry(
        "gemma3_vl_lora", "vlm", "multimodal", "engines.vlm",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="vlm", min_vram_gb=12.0,
    ),
    "vlm_sft": _entry(
        "vlm_sft", "vlm", "multimodal", "engines.vlm",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="vlm", min_vram_gb=12.0,
    ),
    # Audio / Speech
    "whisper_asr_lora": _entry(
        "whisper_asr_lora", "audio", "audio", "engines.audio",
        default_ckpt_type="lora_only", extra_group="audio", min_vram_gb=6.0,
    ),
    "whisper_asr_ft": _entry(
        "whisper_asr_ft", "audio", "audio", "engines.audio",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="audio", min_vram_gb=12.0,
    ),
    "tts_clone": _entry(
        "tts_clone", "audio", "audio", "engines.audio",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="audio", min_vram_gb=8.0,
    ),
    "audio_cls": _entry(
        "audio_cls", "audio", "audio", "engines.audio",
        default_ckpt_type="full_state", extra_group="audio", min_vram_gb=4.0,
    ),
    # Diffusion / Image Gen
    "sdxl_lora": _entry(
        "sdxl_lora", "diffusion", "image", "engines.diffusion",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="lora_only", extra_group="diffusion", min_vram_gb=12.0,
    ),
    "flux_lora": _entry(
        "flux_lora", "diffusion", "image", "engines.diffusion",
        allowed_backends=("modal_l4", "modal_a100", "molab_96g"), default_ckpt_type="lora_only",
        extra_group="diffusion", min_vram_gb=16.0,
    ),
    "dreambooth": _entry(
        "dreambooth", "diffusion", "image", "engines.diffusion",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="diffusion", min_vram_gb=12.0,
    ),
    "controlnet": _entry(
        "controlnet", "diffusion", "image", "engines.diffusion",
        allowed_backends=_HIGH_VRAM_BACKENDS, default_ckpt_type="full_state", extra_group="diffusion", min_vram_gb=12.0,
    ),
    # Tabular / Classical ML
    "xgboost": _entry(
        "xgboost", "tabular", "tabular", "engines.tabular",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="tabular", min_vram_gb=0.0,
    ),
    "lightgbm": _entry(
        "lightgbm", "tabular", "tabular", "engines.tabular",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="tabular", min_vram_gb=0.0,
    ),
    "catboost": _entry(
        "catboost", "tabular", "tabular", "engines.tabular",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="tabular", min_vram_gb=0.0,
    ),
    "sklearn": _entry(
        "sklearn", "tabular", "tabular", "engines.tabular",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="tabular", min_vram_gb=0.0,
    ),
    "pytorch_mlp": _entry(
        "pytorch_mlp", "tabular", "tabular", "engines.tabular",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="tabular", min_vram_gb=0.0,
    ),
    # Time-Series / Forecasting
    "patchtst": _entry(
        "patchtst", "timeseries", "timeseries", "engines.timeseries",
        allowed_backends=_GPU_BACKENDS + ("gh_actions",), default_ckpt_type="full_state",
        extra_group="timeseries", min_vram_gb=2.0,
    ),
    "chronos_ft": _entry(
        "chronos_ft", "timeseries", "timeseries", "engines.timeseries",
        allowed_backends=_GPU_BACKENDS, default_ckpt_type="full_state", extra_group="timeseries", min_vram_gb=6.0,
    ),
    "chronos_eval": _entry(
        "chronos_eval", "timeseries", "timeseries", "engines.timeseries",
        allowed_stages=("eval",), allowed_backends=_GPU_BACKENDS + ("gh_actions",),
        default_ckpt_type="eval", extra_group="timeseries", min_vram_gb=2.0,
    ),
    # Graph / RL
    "pyg_node_cls": _entry(
        "pyg_node_cls", "graph_rl", "graph", "engines.graph_rl",
        allowed_backends=_GPU_BACKENDS + ("gh_actions",), default_ckpt_type="full_state",
        extra_group="graph", min_vram_gb=2.0,
    ),
    "pyg_link_pred": _entry(
        "pyg_link_pred", "graph_rl", "graph", "engines.graph_rl",
        allowed_backends=_GPU_BACKENDS + ("gh_actions",), default_ckpt_type="full_state",
        extra_group="graph", min_vram_gb=2.0,
    ),
    "pyg_graph_cls": _entry(
        "pyg_graph_cls", "graph_rl", "graph", "engines.graph_rl",
        allowed_backends=_GPU_BACKENDS + ("gh_actions",), default_ckpt_type="full_state",
        extra_group="graph", min_vram_gb=2.0,
    ),
    "sb3_ppo": _entry(
        "sb3_ppo", "graph_rl", "rl", "engines.graph_rl",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="rl", min_vram_gb=0.0,
    ),
    "sb3_sac": _entry(
        "sb3_sac", "graph_rl", "rl", "engines.graph_rl",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="rl", min_vram_gb=0.0,
    ),
    "sb3_dqn": _entry(
        "sb3_dqn", "graph_rl", "rl", "engines.graph_rl",
        allowed_backends=_ALL_BACKENDS, default_ckpt_type="full_state", extra_group="rl", min_vram_gb=0.0,
    ),
}

_ENGINE_ALIASES: dict[str, str] = {
    "": "sft_lora",
    "qlora": "sft_lora",
    "llm": "sft_lora",
    "sft": "sft_lora",
    "vision": "vision",
    "vision_ext": "vision_cls",
    "vlm": "vlm_sft",
    "audio": "whisper_asr_lora",
    "diffusion": "sdxl_lora",
    "tabular": "xgboost",
    "timeseries": "patchtst",
    "graph": "pyg_node_cls",
    "rl": "rl_grpo",
    "embed": "embedding",
    "compress": "distill",
}


def resolve_engine(engine: str | None = None, task_type: str | None = None) -> EngineEntry:
    """Resolve an engine/task_type pair to a registered EngineEntry.

    Explicit `task_type` takes precedence when provided. Legacy `engine` values
    (`None`, `""`, `"qlora"`, `"llm"`, `"vision"`) preserve full backward compatibility.
    """
    norm_task = (task_type or "").strip().lower()
    norm_engine = (engine or "").strip().lower()

    if norm_task:
        if norm_task in REGISTRY:
            return REGISTRY[norm_task]
        raise ValueError(f"Unknown task_type: {task_type!r}")

    if norm_engine in REGISTRY:
        return REGISTRY[norm_engine]

    alias = _ENGINE_ALIASES.get(norm_engine)
    if alias and alias in REGISTRY:
        return REGISTRY[alias]

    raise ValueError(f"Unknown engine={engine!r}, task_type={task_type!r}")


def load_engine_callable(entry: EngineEntry) -> Callable[..., Any]:
    """Lazily import and return the callable entrypoint for an EngineEntry."""
    mod = importlib.import_module(entry.module)
    fn = getattr(mod, entry.entrypoint, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Entrypoint {entry.module}.{entry.entrypoint} is missing or not callable")
    return fn


def list_engines(family: str | None = None) -> list[dict[str, Any]]:
    """List registered engine entries, optionally filtered by family."""
    norm_family = (family or "").strip().lower()
    out: list[dict[str, Any]] = []
    for key in sorted(REGISTRY.keys()):
        item = REGISTRY[key]
        if norm_family and item.family.lower() != norm_family:
            continue
        out.append(item.to_dict())
    return out


def check_backend_allowed(entry: EngineEntry, backend: str) -> bool:
    """Return True if the given backend is allowed for the engine entry."""
    return (backend or "").strip().lower() in entry.allowed_backends


def check_stage_allowed(entry: EngineEntry, stage: str) -> bool:
    """Return True if the given stage is allowed for the engine entry."""
    return (stage or "").strip().lower() in entry.allowed_stages
