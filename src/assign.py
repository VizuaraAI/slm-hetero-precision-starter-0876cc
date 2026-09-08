"""Layer-to-backend precision placement.

A transformer is a chain, so the placement problem is a shortest path through a
trellis whose nodes are ``(layer, backend, bits)`` and whose edges carry the
boundary cost of switching backends. That means the optimum is reachable by a
plain dynamic program, exactly, in milliseconds. No reinforcement learning, no
evolutionary search, no gradient estimator, which is a nice property to be able
to state in a paper.

The budgets (latency, memory) are handled by Lagrangian relaxation: solve the
unconstrained DP for a multiplier, sweep the multiplier, keep the cheapest plan
that fits. For a chain with a single resource this is tight in practice and any
gap is reported, so you never quietly present a heuristic as optimal.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from src.hardware import LayerShape, DeviceProfile

Option = Tuple[str, int]  # (backend name, weight bits)


# --------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------


@dataclass
class Plan:
    """One assignment of every block to a (backend, precision) pair."""

    assignments: List[Option]
    quality_loss: float = 0.0
    latency_ms: float = 0.0
    boundary_ms: float = 0.0
    memory_mb: float = 0.0
    energy: float = 0.0
    feasible: bool = True
    solver: str = "dp"

    @property
    def n_layers(self) -> int:
        return len(self.assignments)

    @property
    def avg_bits(self) -> float:
        if not self.assignments:
            return 0.0
        return sum(b for _, b in self.assignments) / len(self.assignments)

    @property
    def n_boundaries(self) -> int:
        return sum(
            1
            for i in range(1, len(self.assignments))
            if self.assignments[i][0] != self.assignments[i - 1][0]
        )

    def engine_histogram(self) -> Dict[str, int]:
        """How many blocks landed on each execution backend."""

        hist: Dict[str, int] = {}
        for engine, _ in self.assignments:
            hist[engine] = hist.get(engine, 0) + 1
        return hist

    def bits_for(self, layer_index: int) -> int:
        return self.assignments[layer_index][1]

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["assignments"] = [{"engine": e, "bits": b} for e, b in self.assignments]
        d["avg_bits"] = self.avg_bits
        d["n_boundaries"] = self.n_boundaries
        d["engine_histogram"] = self.engine_histogram()
        return d

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | pathlib.Path) -> "Plan":
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        plan = Plan(assignments=[(a["engine"], int(a["bits"])) for a in raw["assignments"]])
        for key in ("quality_loss", "latency_ms", "boundary_ms", "memory_mb", "energy"):
            setattr(plan, key, float(raw.get(key, 0.0)))
        plan.feasible = bool(raw.get("feasible", True))
        plan.solver = raw.get("solver", "dp")
        return plan

    def table(self) -> str:
        rows = ["idx  backend  bits", "---  -------  ----"]
        for i, (engine, bits) in enumerate(self.assignments):
            rows.append(f"{i:>3}  {engine:>7}  {bits:>4}")
        return "\n".join(rows)


# --------------------------------------------------------------------------
# sensitivity table
# --------------------------------------------------------------------------


@dataclass
class SensitivityTable:
    """``S[layer][bits]``: quality loss from running that layer at that width.

    Produced by :mod:`src.sensitivity`. Loss is measured against the BF16
    model, so ``S[l][16]`` is 0 by construction. The table is keyed by bit
    width alone; the backend's own grid is carried separately by
    ``DeviceProfile.quality_scale``.
    """

    values: Dict[int, Dict[int, float]] = field(default_factory=dict)

    def get(self, layer: int, bits: int) -> float:
        if bits >= 16:
            return 0.0
        row = self.values.get(layer)
        if row is None:
            raise KeyError(f"no sensitivity measured for layer {layer}")
        if bits not in row:
            raise KeyError(f"no sensitivity measured for layer {layer} at {bits} bits")
        return row[bits]

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {str(l): {str(b): v for b, v in row.items()} for l, row in self.values.items()}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | pathlib.Path) -> "SensitivityTable":
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        return SensitivityTable(
            values={int(l): {int(b): float(v) for b, v in row.items()} for l, row in raw.items()}
        )


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def score_plan(
    assignments: Sequence[Option],
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    group_size: int = 128,
) -> Plan:
    """Exact cost of a fully specified plan, with no relaxation involved."""

    plan = Plan(assignments=list(assignments))
    prev_engine: Optional[str] = None
    for shape, (engine, bits) in zip(shapes, assignments):
        plan.quality_loss += sensitivity.get(shape.index, bits) * profile.quality_scale(engine, bits)
        plan.latency_ms += profile.layer_latency_ms(shape, engine, bits)
        boundary = profile.boundary_latency_ms(prev_engine, engine, shape)
        plan.boundary_ms += boundary
        plan.latency_ms += boundary
        plan.memory_mb += profile.layer_memory_mb(shape, bits, group_size, engine)
        plan.energy += profile.layer_energy(shape, engine, bits)
        prev_engine = engine
    return plan


# --------------------------------------------------------------------------
# the dynamic program
# --------------------------------------------------------------------------


def solve_relaxed(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    candidate_bits: Sequence[int],
    lam_latency: float,
    mu_memory: float = 0.0,
    boundary_quality_weight: float = 0.0,
    pinned_fp16_layers: Sequence[int] = (),
    group_size: int = 128,
) -> List[Option]:
    """Exact DP for the Lagrangian-relaxed objective.

    Minimises ``sum_l S(l, b_l) + lam * latency + mu * memory``, where latency
    includes the backend-boundary term on every edge.
    """

    options = profile.options(candidate_bits)
    if not options:
        raise ValueError("no (backend, bits) option is supported by this profile")
    pinned = set(pinned_fp16_layers)

    # best[o] = (cost so far, back pointer into the previous layer's options)
    best: List[Tuple[float, int]] = []
    backptr: List[List[int]] = []

    for step, shape in enumerate(shapes):
        allowed = [
            i
            for i, (_, bits) in enumerate(options)
            if (bits >= 16 or shape.index not in pinned)
        ]
        if not allowed:
            raise ValueError(f"layer {shape.index} is pinned to FP16 but no backend supports it")

        node_cost = {}
        for i in allowed:
            engine, bits = options[i]
            lat = profile.layer_latency_ms(shape, engine, bits)
            if lat == float("inf"):
                continue
            mem = profile.layer_memory_mb(shape, bits, group_size, engine)
            quality = sensitivity.get(shape.index, bits) * profile.quality_scale(engine, bits)
            node_cost[i] = quality + lam_latency * lat + mu_memory * mem
        if not node_cost:
            raise ValueError(f"no runnable option for layer {shape.index}")

        if step == 0:
            best = [(node_cost.get(i, float("inf")), -1) for i in range(len(options))]
            backptr.append([-1] * len(options))
            continue

        new_best: List[Tuple[float, int]] = []
        row: List[int] = []
        for i in range(len(options)):
            if i not in node_cost:
                new_best.append((float("inf"), -1))
                row.append(-1)
                continue
            engine, _ = options[i]
            arg, val = -1, float("inf")
            for j, (prev_cost, _) in enumerate(best):
                if prev_cost == float("inf"):
                    continue
                prev_engine = options[j][0]
                edge = profile.boundary_latency_ms(prev_engine, engine, shape)
                edge_cost = lam_latency * edge
                if prev_engine != engine:
                    edge_cost += boundary_quality_weight
                total = prev_cost + edge_cost
                if total < val:
                    val, arg = total, j
            new_best.append((val + node_cost[i], arg))
            row.append(arg)
        best = new_best
        backptr.append(row)

    end = min(range(len(options)), key=lambda i: best[i][0])
    if best[end][0] == float("inf"):
        raise ValueError("no feasible path through the trellis")

    path = [end]
    for step in range(len(shapes) - 1, 0, -1):
        path.append(backptr[step][path[-1]])
    path.reverse()
    return [options[i] for i in path]


def solve(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    candidate_bits: Sequence[int],
    latency_budget_ms: float,
    memory_budget_mb: float,
    boundary_quality_weight: float = 0.0,
    pinned_fp16_layers: Sequence[int] = (),
    group_size: int = 128,
    lambda_steps: int = 48,
    lambda_max: float = 50.0,
) -> Plan:
    """Find the lowest quality-loss plan that fits both budgets.

    Sweeps the latency multiplier from 0 upward, and for each value raises the
    memory multiplier only if memory is still violated. Returns the best
    feasible plan found, or the least infeasible one with ``feasible=False``.
    """

    best_feasible: Optional[Plan] = None
    best_any: Optional[Plan] = None

    for step in range(lambda_steps + 1):
        # Geometric sweep: fine near zero, coarse at the top.
        frac = step / max(1, lambda_steps)
        lam = lambda_max * (frac**2)

        for mu in (0.0, 0.05, 0.2, 1.0, 5.0):
            assignments = solve_relaxed(
                shapes,
                profile,
                sensitivity,
                candidate_bits,
                lam_latency=lam,
                mu_memory=mu,
                boundary_quality_weight=boundary_quality_weight,
                pinned_fp16_layers=pinned_fp16_layers,
                group_size=group_size,
            )
            plan = score_plan(assignments, shapes, profile, sensitivity, group_size)
            plan.solver = f"dp(lam={lam:.3f},mu={mu:.2f})"

            if best_any is None or _violation(plan, latency_budget_ms, memory_budget_mb) < _violation(
                best_any, latency_budget_ms, memory_budget_mb
            ):
                best_any = plan

            fits = plan.latency_ms <= latency_budget_ms and plan.memory_mb <= memory_budget_mb
            if fits:
                if best_feasible is None or plan.quality_loss < best_feasible.quality_loss:
                    best_feasible = plan
                break  # memory is satisfied, no need for a larger mu

    if best_feasible is not None:
        best_feasible.feasible = True
        return best_feasible

    assert best_any is not None
    best_any.feasible = False
    return best_any


def _violation(plan: Plan, latency_budget_ms: float, memory_budget_mb: float) -> float:
    return max(0.0, plan.latency_ms - latency_budget_ms) + max(
        0.0, plan.memory_mb - memory_budget_mb
    )


# --------------------------------------------------------------------------
# baselines to compare against
# --------------------------------------------------------------------------


def uniform_plan(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    bits: int,
    engine: str,
    group_size: int = 128,
) -> Plan:
    """Every layer at one precision on one backend: the standard approach."""

    plan = score_plan([(engine, bits)] * len(shapes), shapes, profile, sensitivity, group_size)
    plan.solver = f"uniform(w{bits},{engine})"
    return plan


def sensitivity_only_plan(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    candidate_bits: Sequence[int],
    engine: str,
    latency_budget_ms: float,
    memory_budget_mb: float,
    group_size: int = 128,
    lambda_steps: int = 48,
    lambda_max: float = 50.0,
) -> Plan:
    """Mixed precision, single backend: the HAWQ/HAQ style ablation.

    This is the comparison that isolates the contribution of the backend
    choice, as opposed to the contribution of mixed precision on its own.
    """

    single = DeviceProfile(
        name=f"{profile.name}:{engine}-only",
        engines=[profile.engine(engine)],
        boundary_ms_per_mb={},
        boundary_sync_ms={},
        shared_memory_mb=profile.shared_memory_mb,
    )
    plan = solve(
        shapes,
        single,
        sensitivity,
        candidate_bits,
        latency_budget_ms=latency_budget_ms,
        memory_budget_mb=memory_budget_mb,
        group_size=group_size,
        lambda_steps=lambda_steps,
        lambda_max=lambda_max,
    )
    plan.solver = f"mixed-precision-single-backend({engine})"
    return plan


def greedy_plan(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    candidate_bits: Sequence[int],
    latency_budget_ms: float,
    memory_budget_mb: float,
    group_size: int = 128,
) -> Plan:
    """Cheapest-first greedy, ignoring boundary costs.

    Useful as a sanity check: if the DP does not beat this, either the boundary
    costs in your profile are negligible or something is wrong in the solver.
    """

    options = profile.options(candidate_bits)
    assignments: List[Option] = []
    for shape in shapes:
        viable = [
            o
            for o in options
            if profile.layer_latency_ms(shape, o[0], o[1]) != float("inf")
        ]
        assignments.append(
            min(
                viable,
                key=lambda o: (
                    sensitivity.get(shape.index, o[1]) * profile.quality_scale(o[0], o[1]),
                    profile.layer_latency_ms(shape, o[0], o[1]),
                ),
            )
        )

    # Now trim precision on the least sensitive layers until latency fits.
    plan = score_plan(assignments, shapes, profile, sensitivity, group_size)
    order = sorted(range(len(shapes)), key=lambda i: sensitivity.get(shapes[i].index, min(candidate_bits)))
    for i in order:
        if plan.latency_ms <= latency_budget_ms and plan.memory_mb <= memory_budget_mb:
            break
        cheapest = min(
            (o for o in options if profile.layer_latency_ms(shapes[i], o[0], o[1]) != float("inf")),
            key=lambda o: profile.layer_latency_ms(shapes[i], o[0], o[1]),
        )
        assignments[i] = cheapest
        plan = score_plan(assignments, shapes, profile, sensitivity, group_size)
    plan.solver = "greedy(no boundary awareness)"
    return plan


def pareto_sweep(
    shapes: Sequence[LayerShape],
    profile: DeviceProfile,
    sensitivity: SensitivityTable,
    candidate_bits: Sequence[int],
    memory_budget_mb: float,
    budgets_ms: Sequence[float],
    group_size: int = 128,
) -> List[Plan]:
    """One solved plan per latency budget, for the trade-off curve in Figure 2."""

    plans = []
    for budget in budgets_ms:
        plans.append(
            solve(
                shapes,
                profile,
                sensitivity,
                candidate_bits,
                latency_budget_ms=budget,
                memory_budget_mb=memory_budget_mb,
                group_size=group_size,
            )
        )
    return plans
