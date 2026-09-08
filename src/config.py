"""Run configuration.

One dataclass per stage plus a top level :class:`RunConfig`. Everything is
plain data so a config can be logged, hashed and dropped into an experiment
row without extra plumbing.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    """Which small language model we are compressing."""

    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: Optional[str] = None
    dtype: str = "bfloat16"  # master weights during fine-tuning
    device: str = "cuda"  # "cuda", "cpu", "mps"
    max_seq_len: int = 1024
    trust_remote_code: bool = False


@dataclass
class DataConfig:
    """Calibration set and evaluation sets."""

    calib_dataset: str = "wikitext"
    calib_subset: str = "wikitext-2-raw-v1"
    calib_split: str = "train"
    calib_samples: int = 128

    ppl_dataset: str = "wikitext"
    ppl_subset: str = "wikitext-2-raw-v1"
    ppl_split: str = "test"

    # Downstream tasks scored with simple log-likelihood ranking.
    tasks: List[str] = field(default_factory=lambda: ["arc_easy", "piqa", "hellaswag"])
    task_samples: int = 500

    # Instruction data used for the compression-aware fine-tuning stage.
    sft_dataset: str = "yahma/alpaca-cleaned"
    sft_split: str = "train"
    sft_samples: int = 4000


@dataclass
class QuantConfig:
    """Fake-quantisation settings shared by profiling and fine-tuning."""

    # Candidate bit widths the solver may assign to a layer.
    candidate_bits: List[int] = field(default_factory=lambda: [16, 8, 4, 3])
    # Per-output-channel scales are the norm for weight-only quantisation.
    weight_granularity: str = "per_channel"  # "per_tensor" or "per_channel"
    weight_symmetric: bool = True
    # Group size for sub-8-bit weights, mirroring GPTQ/AWQ style kernels.
    group_size: int = 128
    # Activations follow the backend, not the layer, so they get one setting.
    activation_bits: int = 16
    activation_granularity: str = "per_tensor"
    # Modules inside a block that are quantised. Everything else stays FP16.
    target_module_suffixes: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    # Embeddings and the LM head are kept high precision by default: they are
    # consistently the most sensitive tensors in a sub-1B model.
    keep_fp16_modules: List[str] = field(
        default_factory=lambda: ["embed_tokens", "lm_head"]
    )


@dataclass
class HardwareConfig:
    """Which device profile to plan against."""

    profile: str = "rtx5070_16gb"
    profiles_dir: str = "configs/hardware"
    # Budgets the placement solver must respect. The memory budget counts only
    # blocks on a VRAM-resident backend, so it is an accelerator-memory budget.
    latency_budget_ms: float = 0.65  # per decoded token
    memory_budget_mb: float = 300.0
    # Set to true once you have real on-device measurements to replace the
    # analytic numbers in the profile file.
    use_measured_costs: bool = False
    measured_costs_path: Optional[str] = None


@dataclass
class AssignConfig:
    """Placement solver settings."""

    # Weight on the backend-boundary term when scoring a plan. The DP always
    # accounts for boundary latency; this scales how much a boundary also
    # costs in the quality objective (conversions add rounding noise).
    boundary_quality_weight: float = 0.0
    # Lagrangian sweep resolution for the latency constraint.
    lambda_steps: int = 48
    lambda_max: float = 50.0
    # Force these layer indices to stay at 16 bits (for example the first and
    # last transformer blocks, which are usually the most sensitive).
    pinned_fp16_layers: List[int] = field(default_factory=list)


@dataclass
class FinetuneConfig:
    """Compression-aware fine-tuning."""

    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 8
    lr: float = 1e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0

    # LoRA adapters carry the recovery capacity; base weights stay frozen and
    # fake-quantised so the plan is honoured throughout training.
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05

    # Loss = task + alpha * distillation + beta * boundary consistency.
    distill_alpha: float = 1.0
    distill_temperature: float = 2.0
    boundary_beta: float = 0.1

    # Two-stage co-design: re-run the solver once, part way through training,
    # using sensitivities measured on the partially adapted model.
    reassign_at_fraction: Optional[float] = 0.5

    seed: int = 0
    log_every: int = 20
    save_dir: str = "runs"


@dataclass
class RunConfig:
    """Everything one experiment needs."""

    name: str = "baseline"
    notes: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    assign: AssignConfig = field(default_factory=AssignConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


_SECTIONS = {
    "model": ModelConfig,
    "data": DataConfig,
    "quant": QuantConfig,
    "hardware": HardwareConfig,
    "assign": AssignConfig,
    "finetune": FinetuneConfig,
}


def _build_section(cls, raw: Optional[Dict[str, Any]]):
    if not raw:
        return cls()
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{cls.__name__} got unknown keys: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | pathlib.Path, overrides: Optional[List[str]] = None) -> RunConfig:
    """Load a YAML config, then apply ``a.b=c`` style overrides."""

    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    cfg = RunConfig(
        name=raw.get("name", "baseline"),
        notes=raw.get("notes", ""),
        **{key: _build_section(cls, raw.get(key)) for key, cls in _SECTIONS.items()},
    )
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: RunConfig, item: str) -> None:
    """Apply one ``section.field=value`` override in place."""

    if "=" not in item:
        raise ValueError(f"override must look like section.field=value, got {item!r}")
    dotted, value = item.split("=", 1)
    parts = dotted.split(".")
    target = cfg
    for part in parts[:-1]:
        target = getattr(target, part)
    leaf = parts[-1]
    if not hasattr(target, leaf):
        raise ValueError(f"unknown config field {dotted!r}")
    current = getattr(target, leaf)
    setattr(target, leaf, _coerce(value, current))


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        parts = [p for p in value.split(",") if p != ""]
        if current and isinstance(current[0], int):
            return [int(p) for p in parts]
        return parts
    if current is None:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value
