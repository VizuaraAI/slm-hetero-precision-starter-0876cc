"""Per-layer, per-precision sensitivity profiling.

The solver needs a number ``S(l, b)``: how much quality we lose if block ``l``
runs at ``b`` bits and everything else stays at FP16. Two estimators are
provided, and it is worth measuring both.

``direct``
    Set one block to ``b`` bits, run the calibration set, record the increase
    in cross-entropy against the FP16 model. Exact for the one-block-at-a-time
    assumption, and costs ``n_blocks * n_bits`` forward passes.

``fisher``
    A first-order proxy: weight the squared quantisation error of each weight
    by its squared gradient (the diagonal Fisher information), which is the
    standard Taylor argument behind HAWQ-style methods. Costs one backward
    pass over the calibration set, then the rest is arithmetic.

The direct estimator is the one to report. The Fisher proxy is what makes the
mid-training re-assignment affordable, and the correlation between the two is
itself a result worth putting in the paper.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch

from src.assign import SensitivityTable
from src.quant import QuantLinear, iter_quant_linears, quantize_weight


# --------------------------------------------------------------------------
# shared helper
# --------------------------------------------------------------------------


@torch.no_grad()
def mean_nll(model, batches: Sequence[torch.Tensor]) -> float:
    """Average next-token cross-entropy over the calibration windows."""

    model.eval()
    total, count = 0.0, 0
    for ids in batches:
        out = model(ids, labels=ids)
        total += float(out.loss) * ids.numel()
        count += ids.numel()
    return total / max(1, count)


# --------------------------------------------------------------------------
# direct estimator
# --------------------------------------------------------------------------


def profile_direct(
    model,
    setter,
    batches: Sequence[torch.Tensor],
    candidate_bits: Sequence[int],
    progress: bool = True,
) -> SensitivityTable:
    """Measure the true one-block-at-a-time degradation."""

    setter.set_all(16)
    baseline = mean_nll(model, batches)

    table: Dict[int, Dict[int, float]] = {}
    for i, name in enumerate(setter.names):
        row: Dict[int, float] = {}
        for bits in candidate_bits:
            if bits >= 16:
                row[16] = 0.0
                continue
            setter.set_block(name, bits)
            row[bits] = max(0.0, mean_nll(model, batches) - baseline)
            setter.set_block(name, 16)
        table[i] = row
        if progress:
            summary = " ".join(f"w{b}:{row[b]:.4f}" for b in sorted(row, reverse=True))
            print(f"[sensitivity] block {i:>2} {summary}", flush=True)

    setter.set_all(16)
    return SensitivityTable(values=table)


# --------------------------------------------------------------------------
# Fisher proxy
# --------------------------------------------------------------------------


def _accumulate_squared_grads(
    model, batches: Sequence[torch.Tensor], max_batches: Optional[int] = None
) -> Dict[str, torch.Tensor]:
    """Diagonal Fisher estimate: E[g^2] per quantisable weight."""

    fisher: Dict[str, torch.Tensor] = {}
    quant_modules = dict(iter_quant_linears(model))
    for name, qlin in quant_modules.items():
        qlin.base.weight.requires_grad_(True)
        fisher[name] = torch.zeros_like(qlin.base.weight)

    model.eval()
    used = 0
    for ids in batches[: max_batches or len(batches)]:
        model.zero_grad(set_to_none=True)
        loss = model(ids, labels=ids).loss
        loss.backward()
        for name, qlin in quant_modules.items():
            grad = qlin.base.weight.grad
            if grad is not None:
                fisher[name] += grad.detach() ** 2
        used += 1
    model.zero_grad(set_to_none=True)

    if used:
        for name in fisher:
            fisher[name] /= used
    return fisher


def profile_fisher(
    model,
    setter,
    batches: Sequence[torch.Tensor],
    candidate_bits: Sequence[int],
    group_size: int = 128,
    max_batches: Optional[int] = 16,
    progress: bool = True,
) -> SensitivityTable:
    """Second-order Taylor proxy, one backward pass for the whole table.

    ``S(l, b) ~= 0.5 * sum_w F_w * (w - Q_b(w))^2`` summed over the block.
    """

    setter.set_all(16)
    fisher = _accumulate_squared_grads(model, batches, max_batches=max_batches)

    table: Dict[int, Dict[int, float]] = {}
    for i, block in enumerate(setter.names):
        row: Dict[int, float] = {16: 0.0}
        members = [
            (name, qlin)
            for name, qlin in iter_quant_linears(model)
            if name.startswith(block)
        ]
        for bits in candidate_bits:
            if bits >= 16:
                continue
            total = 0.0
            for name, qlin in members:
                w = qlin.base.weight.detach()
                err = (w - quantize_weight(w, bits, group_size=group_size)) ** 2
                total += float(0.5 * (fisher[name] * err).sum())
            row[bits] = total
        table[i] = row
        if progress:
            summary = " ".join(f"w{b}:{row[b]:.4e}" for b in sorted(row, reverse=True))
            print(f"[fisher] block {i:>2} {summary}", flush=True)

    return SensitivityTable(values=table)


# --------------------------------------------------------------------------
# comparing the two estimators
# --------------------------------------------------------------------------


def rank_correlation(a: SensitivityTable, b: SensitivityTable) -> float:
    """Spearman correlation between two sensitivity tables, flattened.

    The solver only cares about the ordering of layers, so this is the number
    that decides whether the cheap proxy is good enough to re-assign with.
    """

    pairs = [
        (a.get(l, bits), b.get(l, bits))
        for l in sorted(a.values)
        for bits in sorted(a.values[l])
        if bits < 16 and l in b.values and bits in b.values[l]
    ]
    if len(pairs) < 3:
        return float("nan")

    def ranks(values: List[float]) -> List[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            shared = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = shared
            i = j + 1
        return out

    xs = ranks([p[0] for p in pairs])
    ys = ranks([p[1] for p in pairs])
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else float("nan")


def summarise(table: SensitivityTable) -> str:
    """One line per block, easy to paste into an experiment log."""

    lines = []
    for layer in sorted(table.values):
        row = table.values[layer]
        parts = " ".join(f"w{b}={row[b]:.4g}" for b in sorted(row, reverse=True))
        lines.append(f"block {layer:>2}: {parts}")
    return "\n".join(lines)
