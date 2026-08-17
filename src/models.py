"""Model loading and transformer-block bookkeeping.

Everything downstream needs two things from a model: a list of transformer
block names in execution order, and the ability to change the precision of a
single block. This module provides the first and wires up the second by
replacing the block's linear layers with :class:`src.quant.QuantLinear`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from src.config import ModelConfig, QuantConfig
from src.quant import QuantLinear, iter_quant_linears, wrap_linears

# Attribute paths where the common SLM families keep their block list.
_BLOCK_PATHS = (
    "model.layers",  # Llama, Qwen, Mistral, SmolLM, Gemma
    "model.decoder.layers",  # OPT
    "transformer.h",  # GPT-2, GPT-NeoX style
    "transformer.blocks",  # MPT
    "gpt_neox.layers",
)


def _resolve(obj, dotted: str):
    for part in dotted.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


def find_blocks(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    """Return ``(dotted_prefix, block_list)`` for the decoder blocks."""

    for path in _BLOCK_PATHS:
        blocks = _resolve(model, path)
        if isinstance(blocks, (nn.ModuleList, list)) and len(blocks) > 0:
            return path, blocks
    raise ValueError(
        "could not locate the transformer block list. Add this model's "
        f"attribute path to _BLOCK_PATHS in src/models.py. Tried: {_BLOCK_PATHS}"
    )


def block_names(model: nn.Module) -> List[str]:
    prefix, blocks = find_blocks(model)
    return [f"{prefix}.{i}" for i in range(len(blocks))]


def load_model(cfg: ModelConfig, quant: Optional[QuantConfig] = None):
    """Load a causal LM and, if ``quant`` is given, make it precision-settable.

    Returns ``(model, tokenizer, wrapped_names)``.
    """

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, cfg.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.name, revision=cfg.revision, trust_remote_code=cfg.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.name,
        revision=cfg.revision,
        dtype=dtype,
        trust_remote_code=cfg.trust_remote_code,
    )
    model.to(cfg.device)
    model.config.use_cache = False

    wrapped: List[str] = []
    if quant is not None:
        wrapped = wrap_linears(
            model,
            target_suffixes=quant.target_module_suffixes,
            skip_substrings=quant.keep_fp16_modules,
        )
        if not wrapped:
            raise ValueError(
                "no linear layers matched quant.target_module_suffixes. Print "
                "the module names with `python -m src.cli inspect` and update "
                "the config."
            )
        for _, qlin in iter_quant_linears(model):
            qlin.spec.group_size = quant.group_size
            qlin.spec.symmetric = quant.weight_symmetric
            qlin.spec.per_channel = quant.weight_granularity == "per_channel"

    return model, tokenizer, wrapped


def freeze_base_weights(model: nn.Module) -> None:
    """Freeze everything. LoRA adapters get re-enabled afterwards."""

    for p in model.parameters():
        p.requires_grad_(False)


def count_quantizable_params(model: nn.Module) -> int:
    return sum(q.base.weight.numel() for _, q in iter_quant_linears(model))


def describe(model: nn.Module) -> str:
    """A short human-readable summary, printed by ``cli inspect``."""

    prefix, blocks = find_blocks(model)
    quant_names = [n for n, _ in iter_quant_linears(model)]
    total = sum(p.numel() for p in model.parameters())
    lines = [
        f"blocks: {len(blocks)} at '{prefix}.<i>'",
        f"total parameters: {total / 1e6:.1f}M",
        f"quantisable linear layers: {len(quant_names)}",
        f"quantisable parameters: {count_quantizable_params(model) / 1e6:.1f}M",
    ]
    if quant_names:
        lines.append("first few wrapped modules:")
        lines.extend(f"  {n}" for n in quant_names[:6])
    return "\n".join(lines)


class BlockPrecisionSetter:
    """Convenience handle for applying a :class:`src.assign.Plan` to a model."""

    def __init__(self, model: nn.Module, quant: QuantConfig) -> None:
        self.model = model
        self.quant = quant
        self.names = block_names(model)

    def apply_plan(self, plan) -> int:
        """Set every block to the precision the plan chose. Returns modules hit."""

        if len(plan.assignments) != len(self.names):
            raise ValueError(
                f"plan covers {len(plan.assignments)} blocks but the model has "
                f"{len(self.names)}"
            )
        touched = 0
        for name, (_engine, bits) in zip(self.names, plan.assignments):
            touched += self.set_block(name, bits)
        return touched

    def set_block(self, block_name: str, bits: int) -> int:
        from src.quant import set_layer_precision

        return set_layer_precision(
            self.model,
            layer_prefix=block_name,
            weight_bits=bits,
            activation_bits=self.quant.activation_bits,
            group_size=self.quant.group_size,
            symmetric=self.quant.weight_symmetric,
            per_channel=self.quant.weight_granularity == "per_channel",
        )

    def set_all(self, bits: int) -> int:
        return sum(self.set_block(name, bits) for name in self.names)
