"""Cost model for a heterogeneous shared-memory SoC.

The assumption this project is built on: CPU, GPU and NPU sit on one die and
share one physical memory pool, so moving a layer from one engine to another
does *not* copy the weights. What it does cost is a boundary event: the
activation tensor has to be flushed to a point both engines agree on, possibly
re-tiled, possibly converted between dtypes, and the two command queues have
to synchronise. That boundary cost is small but not zero, and it is exactly
what a naive "put the cheap layers on the NPU" heuristic forgets.

A profile is a YAML file under ``configs/hardware/``. Start with the analytic
numbers, then replace them with measurements from your own device using
``scripts/measure_engines.py``; nothing downstream changes when you do.
"""

from __future__ import annotations

import dataclasses
import pathlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import yaml


@dataclass
class LayerShape:
    """Everything the cost model needs to know about one transformer block."""

    index: int
    name: str
    params: int  # quantisable parameters in this block
    macs_per_token: int  # multiply-accumulates for one decoded token
    act_elems: int  # elements in the block's output activation, per token


@dataclass
class Engine:
    """One processing engine on the SoC."""

    name: str
    supported_bits: List[int]
    # Effective throughput in giga-MACs per second, per precision. Real chips
    # are super-linear in the low-bit direction on the NPU and roughly flat on
    # the CPU, which is the whole reason a mixed plan can win.
    gmacs_per_s: Dict[int, float]
    # Sustained share of memory bandwidth this engine gets, in GB/s.
    mem_bw_gb_s: float
    # Fixed per-layer dispatch/launch overhead in milliseconds.
    dispatch_ms: float = 0.0
    # Relative energy per MAC, normalised so that the GPU at 16 bits is 1.0.
    energy_per_mac: Dict[int, float] = field(default_factory=dict)

    def supports(self, bits: int) -> bool:
        return bits in self.supported_bits


@dataclass
class SoCProfile:
    """A named device: its engines and the cost of crossing between them."""

    name: str
    engines: List[Engine]
    # boundary_ms[(from_engine, to_engine)] per megabyte of activation moved
    # across the boundary, plus a fixed synchronisation term.
    boundary_ms_per_mb: Dict[str, float] = field(default_factory=dict)
    boundary_sync_ms: Dict[str, float] = field(default_factory=dict)
    # Total shared memory available to the model, in megabytes.
    shared_memory_mb: float = 4096.0
    notes: str = ""

    # ---------------------------------------------------------------- lookup

    def engine(self, name: str) -> Engine:
        for e in self.engines:
            if e.name == name:
                return e
        raise KeyError(f"no engine named {name!r} in profile {self.name!r}")

    @property
    def engine_names(self) -> List[str]:
        return [e.name for e in self.engines]

    def options(self, candidate_bits: Sequence[int]) -> List[tuple]:
        """Every (engine, bits) pair this device can actually run."""

        return [
            (e.name, b)
            for e in self.engines
            for b in candidate_bits
            if e.supports(b)
        ]

    # ------------------------------------------------------------------ cost

    def layer_latency_ms(self, layer: LayerShape, engine_name: str, bits: int) -> float:
        """Compute-bound and bandwidth-bound estimate, whichever is worse.

        Decoding one token from a small language model is almost always
        bandwidth bound, so the second term usually dominates. That is also
        why dropping bits helps so much: it shrinks the bytes you have to read
        for every single token.
        """

        e = self.engine(engine_name)
        if not e.supports(bits):
            return float("inf")

        gmacs = e.gmacs_per_s.get(bits)
        if not gmacs:
            return float("inf")
        compute_ms = (layer.macs_per_token / 1e9) / gmacs * 1e3

        weight_mb = layer.params * bits / 8.0 / 1e6
        bandwidth_ms = weight_mb / (e.mem_bw_gb_s * 1e3) * 1e3

        return max(compute_ms, bandwidth_ms) + e.dispatch_ms

    def layer_energy(self, layer: LayerShape, engine_name: str, bits: int) -> float:
        """Relative energy for one token, in arbitrary but consistent units."""

        e = self.engine(engine_name)
        per_mac = e.energy_per_mac.get(bits)
        if per_mac is None:
            per_mac = e.energy_per_mac.get(16, 1.0) * (bits / 16.0)
        return layer.macs_per_token * per_mac / 1e9

    def boundary_key(self, src: str, dst: str) -> str:
        return f"{src}->{dst}"

    def boundary_latency_ms(
        self, src: Optional[str], dst: str, layer: LayerShape, act_bytes: int = 2
    ) -> float:
        """Cost of handing the activation from ``src`` to ``dst``.

        ``src is None`` means this is the first layer, so there is nothing to
        hand over. Staying on the same engine is free.
        """

        if src is None or src == dst:
            return 0.0
        key = self.boundary_key(src, dst)
        act_mb = layer.act_elems * act_bytes / 1e6
        per_mb = self.boundary_ms_per_mb.get(key, 0.0)
        sync = self.boundary_sync_ms.get(key, 0.0)
        return sync + per_mb * act_mb

    def layer_memory_mb(self, layer: LayerShape, bits: int, group_size: int = 128) -> float:
        """Resident weight bytes for this layer under the given precision."""

        mb = layer.params * bits / 8.0 / 1e6
        if bits < 16 and group_size > 0:
            # One FP16 scale per group of `group_size` input elements.
            mb += layer.params / group_size * 2.0 / 1e6
        return mb

    # ------------------------------------------------------------------- io

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def _int_keys(d: Optional[dict]) -> Dict[int, float]:
    return {int(k): float(v) for k, v in (d or {}).items()}


def load_profile(name: str, profiles_dir: str = "configs/hardware") -> SoCProfile:
    """Load ``<profiles_dir>/<name>.yaml``."""

    path = pathlib.Path(profiles_dir) / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in pathlib.Path(profiles_dir).glob("*.yaml"))
        raise FileNotFoundError(f"no profile {name!r} in {profiles_dir} (have: {available})")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    engines = [
        Engine(
            name=e["name"],
            supported_bits=[int(b) for b in e["supported_bits"]],
            gmacs_per_s=_int_keys(e.get("gmacs_per_s")),
            mem_bw_gb_s=float(e["mem_bw_gb_s"]),
            dispatch_ms=float(e.get("dispatch_ms", 0.0)),
            energy_per_mac=_int_keys(e.get("energy_per_mac")),
        )
        for e in raw["engines"]
    ]
    return SoCProfile(
        name=raw.get("name", name),
        engines=engines,
        boundary_ms_per_mb={k: float(v) for k, v in (raw.get("boundary_ms_per_mb") or {}).items()},
        boundary_sync_ms={k: float(v) for k, v in (raw.get("boundary_sync_ms") or {}).items()},
        shared_memory_mb=float(raw.get("shared_memory_mb", 4096.0)),
        notes=raw.get("notes", ""),
    )


def apply_measurements(profile: SoCProfile, path: str) -> SoCProfile:
    """Overlay measured numbers produced by ``scripts/measure_engines.py``.

    The measurement file only needs the fields you actually measured; anything
    missing keeps the analytic value, so you can replace the model one engine
    at a time as you get access to hardware.
    """

    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    for e_raw in raw.get("engines", []):
        engine = profile.engine(e_raw["name"])
        if "gmacs_per_s" in e_raw:
            engine.gmacs_per_s.update(_int_keys(e_raw["gmacs_per_s"]))
        if "mem_bw_gb_s" in e_raw:
            engine.mem_bw_gb_s = float(e_raw["mem_bw_gb_s"])
        if "dispatch_ms" in e_raw:
            engine.dispatch_ms = float(e_raw["dispatch_ms"])
    for key, value in (raw.get("boundary_ms_per_mb") or {}).items():
        profile.boundary_ms_per_mb[key] = float(value)
    for key, value in (raw.get("boundary_sync_ms") or {}).items():
        profile.boundary_sync_ms[key] = float(value)
    return profile


# --------------------------------------------------------------------------
# describing a model to the cost model
# --------------------------------------------------------------------------


def layer_shapes_from_dims(
    n_layers: int,
    hidden: int,
    intermediate: int,
    n_heads: int,
    n_kv_heads: Optional[int] = None,
    name_fmt: str = "model.layers.{i}",
) -> List[LayerShape]:
    """Analytic block shapes from a config, useful before you load weights."""

    n_kv_heads = n_kv_heads or n_heads
    head_dim = hidden // n_heads
    kv_dim = head_dim * n_kv_heads

    attn_params = hidden * hidden + 2 * hidden * kv_dim + hidden * hidden
    mlp_params = 3 * hidden * intermediate
    params = attn_params + mlp_params

    return [
        LayerShape(
            index=i,
            name=name_fmt.format(i=i),
            params=params,
            macs_per_token=params,  # one MAC per weight per decoded token
            act_elems=hidden,
        )
        for i in range(n_layers)
    ]


def layer_shapes_from_model(model, block_names: Iterable[str]) -> List[LayerShape]:
    """Block shapes measured from a live model, counting quantisable weights."""

    from src.quant import QuantLinear  # local import to keep this module light

    shapes: List[LayerShape] = []
    named = dict(model.named_modules())
    hidden = int(getattr(model.config, "hidden_size", 0))
    for i, block_name in enumerate(block_names):
        block = named[block_name]
        params = 0
        for sub in block.modules():
            if isinstance(sub, QuantLinear):
                params += sub.base.weight.numel()
        shapes.append(
            LayerShape(
                index=i,
                name=block_name,
                params=params,
                macs_per_token=params,
                act_elems=hidden,
            )
        )
    return shapes
