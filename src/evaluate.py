"""Evaluation: quality, then cost.

Quality is perplexity on a held-out split plus length-normalised accuracy on a
few multiple-choice tasks. Cost is whatever the hardware profile says, which is
an estimate until you replace the profile with real measurements. Keep the two
clearly separated in every table you produce: a reviewer will believe measured
accuracy and modelled latency, but only if you say which is which.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from src.assign import Plan
from src.hardware import LayerShape, DeviceProfile


@dataclass
class EvalResult:
    name: str
    perplexity: float = float("nan")
    task_accuracy: Dict[str, float] = field(default_factory=dict)
    avg_bits: float = float("nan")
    latency_ms_per_token: float = float("nan")
    boundary_ms: float = float("nan")
    memory_mb: float = float("nan")
    energy: float = float("nan")
    n_boundaries: int = 0
    engine_histogram: Dict[str, int] = field(default_factory=dict)
    cost_source: str = "modelled"

    @property
    def mean_accuracy(self) -> float:
        if not self.task_accuracy:
            return float("nan")
        return sum(self.task_accuracy.values()) / len(self.task_accuracy)

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["mean_accuracy"] = self.mean_accuracy
        return d

    def row(self) -> str:
        """One line in the format of the paper's results table."""

        acc = f"{self.mean_accuracy * 100:.1f}" if self.task_accuracy else "n/a"
        return (
            f"{self.name:<34} {self.avg_bits:>5.2f} {self.perplexity:>8.2f} "
            f"{acc:>7} {self.latency_ms_per_token:>8.2f} {self.memory_mb:>8.1f}"
        )


HEADER = (
    f"{'method':<34} {'bits':>5} {'ppl':>8} {'acc%':>7} {'ms/tok':>8} {'MB':>8}"
)


# --------------------------------------------------------------------------
# quality
# --------------------------------------------------------------------------


@torch.no_grad()
def perplexity(model, windows: Sequence[torch.Tensor]) -> float:
    """Standard sliding-window perplexity over non-overlapping chunks."""

    model.eval()
    total_nll, total_tokens = 0.0, 0
    for ids in windows:
        out = model(ids, labels=ids)
        n = ids.numel()
        total_nll += float(out.loss) * n
        total_tokens += n
    if total_tokens == 0:
        return float("nan")
    return math.exp(total_nll / total_tokens)


@torch.no_grad()
def _choice_logprob(model, tokenizer, context: str, choice: str, device: str) -> float:
    """Length-normalised log probability of ``choice`` following ``context``."""

    ctx_ids = tokenizer(context, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(context + choice, return_tensors="pt").input_ids.to(device)
    n_choice = full_ids.shape[1] - ctx_ids.shape[1]
    if n_choice <= 0:
        return float("-inf")

    logits = model(full_ids).logits[:, :-1]
    targets = full_ids[:, 1:]
    logprobs = F.log_softmax(logits.float(), dim=-1)
    picked = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
    return float(picked[-n_choice:].sum()) / n_choice


@torch.no_grad()
def mc_accuracy(model, tokenizer, examples: Sequence[dict], device: str = "cpu") -> float:
    """Accuracy on normalised multiple-choice examples from :mod:`src.data`."""

    model.eval()
    correct = 0
    for ex in examples:
        scores = [
            _choice_logprob(model, tokenizer, str(ex["context"]), str(c), device)
            for c in ex["choices"]  # type: ignore[union-attr]
        ]
        if int(max(range(len(scores)), key=lambda i: scores[i])) == int(ex["gold"]):
            correct += 1
    return correct / max(1, len(examples))


def evaluate_quality(
    model,
    tokenizer,
    ppl_windows: Sequence[torch.Tensor],
    task_examples: Dict[str, Sequence[dict]],
    device: str = "cpu",
) -> Dict[str, object]:
    return {
        "perplexity": perplexity(model, ppl_windows),
        "task_accuracy": {
            task: mc_accuracy(model, tokenizer, examples, device)
            for task, examples in task_examples.items()
        },
    }


# --------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------


def cost_from_plan(
    plan: Plan, shapes: Sequence[LayerShape], profile: DeviceProfile
) -> Dict[str, object]:
    """Pull the modelled cost numbers out of an already-scored plan."""

    return {
        "avg_bits": plan.avg_bits,
        "latency_ms_per_token": plan.latency_ms,
        "boundary_ms": plan.boundary_ms,
        "memory_mb": plan.memory_mb,
        "energy": plan.energy,
        "n_boundaries": plan.n_boundaries,
        "engine_histogram": plan.engine_histogram(),
    }


@torch.no_grad()
def measured_decode_latency(
    model, tokenizer, prompt: str = "Hello", n_tokens: int = 32, warmup: int = 4
) -> float:
    """Wall-clock milliseconds per decoded token on the machine you are on.

    This is not the device-profile number; it is a sanity check that the
    fake-quantised model still runs, and a reference point for how far the
    modelled latency is from anything real. Report it as such.
    """

    import time

    model.eval()
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(next(model.parameters()).device)
    for _ in range(warmup):
        model(ids)

    start = time.perf_counter()
    cur = ids
    for _ in range(n_tokens):
        logits = model(cur).logits[:, -1:]
        cur = torch.cat([cur, logits.argmax(dim=-1)], dim=1)
    elapsed = time.perf_counter() - start
    return elapsed / n_tokens * 1e3


# --------------------------------------------------------------------------
# putting it together
# --------------------------------------------------------------------------


def evaluate_plan(
    name: str,
    model,
    tokenizer,
    setter,
    plan: Plan,
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    ppl_windows: Sequence[torch.Tensor],
    task_examples: Dict[str, Sequence[dict]],
    device: str = "cpu",
    cost_source: str = "modelled",
) -> EvalResult:
    setter.apply_plan(plan)
    quality = evaluate_quality(model, tokenizer, ppl_windows, task_examples, device)
    cost = cost_from_plan(plan, shapes, profile)
    return EvalResult(
        name=name,
        perplexity=float(quality["perplexity"]),  # type: ignore[arg-type]
        task_accuracy=dict(quality["task_accuracy"]),  # type: ignore[arg-type]
        cost_source=cost_source,
        **cost,  # type: ignore[arg-type]
    )


def save_results(results: Sequence[EvalResult], path: str | pathlib.Path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8"
    )


def render_table(results: Sequence[EvalResult]) -> str:
    lines = [HEADER, "-" * len(HEADER)]
    lines.extend(r.row() for r in results)
    return "\n".join(lines)


def render_latex_rows(results: Sequence[EvalResult]) -> str:
    """Rows you can paste straight into the paper's results table."""

    out = []
    for r in results:
        acc = f"{r.mean_accuracy * 100:.1f}" if r.task_accuracy else "--"
        out.append(
            f"{r.name} & {r.avg_bits:.2f} & {r.perplexity:.2f} & {acc} & "
            f"{r.latency_ms_per_token:.1f} & {r.memory_mb:.0f} \\\\"
        )
    return "\n".join(out)
