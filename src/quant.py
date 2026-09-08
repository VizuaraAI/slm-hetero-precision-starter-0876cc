"""Fake quantisation primitives.

Everything in this project is simulated quantisation: weights stay in floating
point and are rounded to the assigned grid on the forward pass, with a
straight-through estimator on the backward pass. That is what lets you study
the accuracy side of a precision plan on your own GPU, before you ever build
the matching low-bit kernel.

The one detail worth being careful about is that the grid must match what the
target kernel actually does. Weight-only, symmetric, per-output-channel, with
a group size for sub-8-bit is the common denominator across GPTQ, AWQ and the
Marlin-style weight-only kernels, so that is the default here. It is also the
reference grid the hardware profile's ``quality_factor`` is measured against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# rounding
# --------------------------------------------------------------------------


class _RoundSTE(torch.autograd.Function):
    """``round`` with a straight-through gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        return grad_out


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return _RoundSTE.apply(x)


def _reshape_groups(w: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int]:
    """Split the input dimension of ``[out, in]`` into groups.

    Returns the reshaped tensor and the number of groups. If ``in`` is not
    divisible by ``group_size`` we fall back to one group per row, which is
    exactly per-channel quantisation.
    """

    out_features, in_features = w.shape
    if group_size <= 0 or in_features % group_size != 0:
        return w.reshape(out_features, 1, in_features), 1
    n_groups = in_features // group_size
    return w.reshape(out_features, n_groups, group_size), n_groups


def quantize_weight(
    w: torch.Tensor,
    bits: int,
    symmetric: bool = True,
    per_channel: bool = True,
    group_size: int = 128,
) -> torch.Tensor:
    """Fake-quantise a 2D weight matrix ``[out_features, in_features]``.

    ``bits >= 16`` is a no-op, which keeps the "this layer stays in FP16"
    case free of any numerical difference.
    """

    if bits >= 16:
        return w
    if w.dim() != 2:
        raise ValueError(f"expected a 2D weight, got shape {tuple(w.shape)}")

    grouped, _ = _reshape_groups(w, group_size if per_channel else 0)

    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = grouped.abs().amax(dim=-1, keepdim=True) / qmax
        scale = scale.clamp(min=1e-8)
        q = round_ste(grouped / scale).clamp(-qmax - 1, qmax)
        deq = q * scale
    else:
        qmax = 2**bits - 1
        lo = grouped.amin(dim=-1, keepdim=True)
        hi = grouped.amax(dim=-1, keepdim=True)
        scale = ((hi - lo) / qmax).clamp(min=1e-8)
        zero = round_ste(-lo / scale)
        q = (round_ste(grouped / scale) + zero).clamp(0, qmax)
        deq = (q - zero) * scale

    return deq.reshape(w.shape)


def quantize_activation(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor fake quantisation for activations."""

    if bits >= 16:
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = (x.detach().abs().amax() / qmax).clamp(min=1e-8)
    return round_ste(x / scale).clamp(-qmax - 1, qmax) * scale


# --------------------------------------------------------------------------
# module wrapper
# --------------------------------------------------------------------------


@dataclass
class QuantSpec:
    """The precision a single linear layer runs at."""

    weight_bits: int = 16
    activation_bits: int = 16
    symmetric: bool = True
    per_channel: bool = True
    group_size: int = 128

    @property
    def is_fp16(self) -> bool:
        return self.weight_bits >= 16 and self.activation_bits >= 16


class QuantLinear(nn.Module):
    """Wraps an ``nn.Linear`` and fake-quantises it on every forward pass.

    The wrapped module is kept as a child so that LoRA adapters, gradient
    checkpointing and ``state_dict`` round-trips all keep working. Setting
    :attr:`spec` at any time changes the precision immediately, which is what
    makes both sensitivity profiling and mid-training re-assignment cheap.
    """

    def __init__(self, base: nn.Linear, spec: Optional[QuantSpec] = None) -> None:
        super().__init__()
        self.base = base
        self.spec = spec or QuantSpec()

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def effective_weight(self) -> torch.Tensor:
        return quantize_weight(
            self.base.weight,
            bits=self.spec.weight_bits,
            symmetric=self.spec.symmetric,
            per_channel=self.spec.per_channel,
            group_size=self.spec.group_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.activation_bits < 16:
            x = quantize_activation(x, self.spec.activation_bits)
        return nn.functional.linear(x, self.effective_weight(), self.base.bias)

    def extra_repr(self) -> str:
        return f"w{self.spec.weight_bits}a{self.spec.activation_bits}"


# --------------------------------------------------------------------------
# wiring quantisation into a model
# --------------------------------------------------------------------------


def _should_wrap(name: str, targets: Iterable[str], skip: Iterable[str]) -> bool:
    if any(s in name for s in skip):
        return False
    return any(name.endswith(t) for t in targets)


def wrap_linears(
    module: nn.Module,
    target_suffixes: Iterable[str],
    skip_substrings: Iterable[str] = (),
    prefix: str = "",
) -> List[str]:
    """Replace matching ``nn.Linear`` children with :class:`QuantLinear`.

    Returns the fully qualified names that were wrapped, in traversal order.
    """

    wrapped: List[str] = []
    for child_name, child in list(module.named_children()):
        full = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.Linear) and _should_wrap(full, target_suffixes, skip_substrings):
            setattr(module, child_name, QuantLinear(child))
            wrapped.append(full)
        else:
            wrapped.extend(wrap_linears(child, target_suffixes, skip_substrings, full))
    return wrapped


def iter_quant_linears(module: nn.Module) -> Iterable[Tuple[str, QuantLinear]]:
    for name, sub in module.named_modules():
        if isinstance(sub, QuantLinear):
            yield name, sub


def set_layer_precision(
    module: nn.Module,
    layer_prefix: str,
    weight_bits: int,
    activation_bits: int = 16,
    group_size: int = 128,
    symmetric: bool = True,
    per_channel: bool = True,
) -> int:
    """Set the precision of every :class:`QuantLinear` under ``layer_prefix``.

    Returns how many modules were touched, so callers can assert that a plan
    was actually applied instead of silently matching nothing.
    """

    spec = QuantSpec(
        weight_bits=weight_bits,
        activation_bits=activation_bits,
        symmetric=symmetric,
        per_channel=per_channel,
        group_size=group_size,
    )
    touched = 0
    for name, qlin in iter_quant_linears(module):
        if name.startswith(layer_prefix):
            qlin.spec = spec
            touched += 1
    return touched


def set_all_precision(module: nn.Module, weight_bits: int, activation_bits: int = 16) -> int:
    touched = 0
    for _, qlin in iter_quant_linears(module):
        qlin.spec = QuantSpec(
            weight_bits=weight_bits,
            activation_bits=activation_bits,
            group_size=qlin.spec.group_size,
            symmetric=qlin.spec.symmetric,
            per_channel=qlin.spec.per_channel,
        )
        touched += 1
    return touched


def quantized_size_mb(module: nn.Module, default_bits: int = 16) -> float:
    """Bytes a plan would occupy, counting scales, in megabytes."""

    total_bits = 0.0
    for _, qlin in iter_quant_linears(module):
        w = qlin.base.weight
        bits = qlin.spec.weight_bits
        total_bits += w.numel() * bits
        if bits < 16:
            group = qlin.spec.group_size if qlin.spec.group_size > 0 else w.shape[1]
            n_groups = max(1, w.shape[1] // group)
            total_bits += w.shape[0] * n_groups * 16  # one FP16 scale per group
    seen = {id(q.base.weight) for _, q in iter_quant_linears(module)}
    for p in module.parameters():
        if id(p) not in seen:
            total_bits += p.numel() * default_bits
    return total_bits / 8.0 / 1e6
