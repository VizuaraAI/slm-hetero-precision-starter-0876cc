"""Compression-aware fine-tuning under a fixed precision plan.

The model is trained while every block is fake-quantised at exactly the width
the solver assigned to it, so the adapters learn to compensate for the errors
the deployed model will actually make. Three terms make up the loss:

``L_task``
    ordinary next-token cross-entropy on the instruction data.

``L_distill``
    KL from the FP16 teacher's next-token distribution. The teacher is not a
    second model: it is this same model with all blocks temporarily at 16 bits
    and the adapters switched off, which costs one extra forward pass and no
    extra memory.

``L_boundary``
    hidden-state MSE against the teacher, measured only at the blocks where the
    plan crosses from one backend to another. Those are the points where the
    deployed pipeline will re-tile and re-quantise the activation, so they are
    the points where drift is most expensive.

Two-stage co-design: part way through training, sensitivities are re-measured
on the partially adapted model and the solver is run again. Sensitivity is not
a fixed property of a pretrained model; adapters change it, so a plan chosen
before any training is chosen from stale information.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.assign import Plan, SensitivityTable
from src.config import RunConfig
from src.quant import QuantLinear, iter_quant_linears


# --------------------------------------------------------------------------
# LoRA
# --------------------------------------------------------------------------


class LoRAQuantLinear(nn.Module):
    """A :class:`QuantLinear` plus a trainable low-rank update.

    The base weight stays frozen and fake-quantised; only ``A`` and ``B`` get
    gradients. ``B`` starts at zero so the model is unchanged at step 0.
    """

    def __init__(self, inner: QuantLinear, rank: int, alpha: int, dropout: float) -> None:
        super().__init__()
        self.inner = inner
        in_features = inner.base.in_features
        out_features = inner.base.out_features
        self.rank = rank
        self.scaling = alpha / rank if rank > 0 else 0.0
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if not self.enabled or self.rank == 0:
            return out
        update = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return out + update * self.scaling


def add_lora(model: nn.Module, rank: int, alpha: int, dropout: float) -> List[str]:
    """Wrap every :class:`QuantLinear` in a LoRA adapter. Returns their names."""

    added: List[str] = []

    def recurse(module: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(module.named_children()):
            full = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, QuantLinear):
                setattr(module, child_name, LoRAQuantLinear(child, rank, alpha, dropout))
                added.append(full)
            else:
                recurse(child, full)

    recurse(model)
    return added


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for sub in model.modules():
        if isinstance(sub, LoRAQuantLinear):
            sub.enabled = enabled


def lora_parameters(model: nn.Module):
    for sub in model.modules():
        if isinstance(sub, LoRAQuantLinear):
            yield sub.lora_A
            yield sub.lora_B


def save_adapters(model: nn.Module, path: str | pathlib.Path) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if "lora_" in name
    }
    torch.save(state, path)


def load_adapters(model: nn.Module, path: str | pathlib.Path) -> None:
    state = torch.load(path, map_location="cpu")
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys:
        raise ValueError(f"adapter file has unexpected keys: {missing.unexpected_keys[:4]}")


# --------------------------------------------------------------------------
# teacher forward
# --------------------------------------------------------------------------


class TeacherContext:
    """Temporarily turn the student back into the FP16 reference model."""

    def __init__(self, model: nn.Module, setter) -> None:
        self.model = model
        self.setter = setter
        self._saved: Dict[str, tuple] = {}

    def __enter__(self):
        self._saved = {
            name: (q.spec.weight_bits, q.spec.activation_bits)
            for name, q in iter_quant_linears(self.model)
        }
        self.setter.set_all(16)
        set_lora_enabled(self.model, False)
        return self.model

    def __exit__(self, *exc) -> None:
        for name, q in iter_quant_linears(self.model):
            wbits, abits = self._saved[name]
            q.spec.weight_bits = wbits
            q.spec.activation_bits = abits
        set_lora_enabled(self.model, True)
        self._saved = {}
        return None


# --------------------------------------------------------------------------
# losses
# --------------------------------------------------------------------------


def distillation_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    t = max(1e-3, temperature)
    student = F.log_softmax(student_logits / t, dim=-1)
    teacher = F.softmax(teacher_logits / t, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * (t * t)


def boundary_layers(plan: Plan) -> List[int]:
    """Indices of blocks whose output crosses to a different backend."""

    return [
        i
        for i in range(len(plan.assignments) - 1)
        if plan.assignments[i][0] != plan.assignments[i + 1][0]
    ]


def boundary_loss(
    student_hidden: Sequence[torch.Tensor],
    teacher_hidden: Sequence[torch.Tensor],
    indices: Sequence[int],
) -> torch.Tensor:
    """MSE between student and teacher hidden states at backend boundaries.

    ``hidden_states`` from a Hugging Face model has ``n_blocks + 1`` entries
    (the embedding output first), so block ``i``'s output is at index ``i+1``.
    """

    if not indices:
        return student_hidden[0].new_zeros(())
    terms = [
        F.mse_loss(student_hidden[i + 1], teacher_hidden[i + 1].detach())
        for i in indices
    ]
    return torch.stack(terms).mean()


# --------------------------------------------------------------------------
# the training loop
# --------------------------------------------------------------------------


@dataclass
class TrainState:
    step: int = 0
    seen: int = 0
    last_loss: float = float("nan")
    history: List[Dict[str, float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history is None:
            self.history = []


def train(
    model: nn.Module,
    setter,
    plan: Plan,
    batches_fn,
    cfg: RunConfig,
    reassign_fn=None,
    total_steps: Optional[int] = None,
) -> TrainState:
    """Run compression-aware fine-tuning.

    ``batches_fn(epoch)`` yields training batches. ``reassign_fn(model)``, if
    given, returns a fresh :class:`Plan`; it is called once at
    ``cfg.finetune.reassign_at_fraction`` through training.
    """

    ft = cfg.finetune
    torch.manual_seed(ft.seed)

    setter.apply_plan(plan)
    params = [p for p in lora_parameters(model)]
    if not params:
        raise ValueError("no LoRA parameters found. Call add_lora() before train().")
    for p in params:
        p.requires_grad_(True)

    optimiser = torch.optim.AdamW(params, lr=ft.lr, weight_decay=ft.weight_decay)
    state = TrainState()
    bounds = boundary_layers(plan)
    reassigned = reassign_fn is None or ft.reassign_at_fraction is None

    def lr_at(step: int) -> float:
        if not total_steps:
            return ft.lr
        warmup = max(1, int(total_steps * ft.warmup_ratio))
        if step < warmup:
            return ft.lr * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return ft.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    model.train()
    for epoch in range(ft.epochs):
        for batch in batches_fn(epoch):
            need_hidden = ft.boundary_beta > 0 and bool(bounds)

            with torch.no_grad(), TeacherContext(model, setter):
                teacher = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_hidden_states=need_hidden,
                )

            student = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                output_hidden_states=need_hidden,
            )

            loss = student.loss
            parts = {"task": float(student.loss)}

            if ft.distill_alpha > 0:
                kd = distillation_loss(student.logits, teacher.logits, ft.distill_temperature)
                loss = loss + ft.distill_alpha * kd
                parts["distill"] = float(kd)

            if need_hidden:
                bd = boundary_loss(student.hidden_states, teacher.hidden_states, bounds)
                loss = loss + ft.boundary_beta * bd
                parts["boundary"] = float(bd)

            (loss / ft.grad_accum).backward()
            state.seen += 1

            if state.seen % ft.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, ft.max_grad_norm)
                for group in optimiser.param_groups:
                    group["lr"] = lr_at(state.step)
                optimiser.step()
                optimiser.zero_grad(set_to_none=True)
                state.step += 1
                state.last_loss = float(loss)
                parts["step"] = state.step
                parts["total"] = float(loss)
                state.history.append(parts)

                if state.step % ft.log_every == 0:
                    rendered = " ".join(
                        f"{k}={v:.4f}" for k, v in parts.items() if k != "step"
                    )
                    print(f"[train] step {state.step:>5} {rendered}", flush=True)

                if (
                    not reassigned
                    and total_steps
                    and state.step >= int(total_steps * ft.reassign_at_fraction)
                ):
                    print("[train] re-running the placement solver", flush=True)
                    plan = reassign_fn(model)
                    setter.apply_plan(plan)
                    bounds = boundary_layers(plan)
                    reassigned = True
                    print(f"[train] new plan: {plan.engine_histogram()} "
                          f"avg_bits={plan.avg_bits:.2f}", flush=True)

    model.eval()
    return state
