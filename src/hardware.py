"""Cost model for one accelerator and the execution backends it offers.

The assumption this project is built on: a single GPU is not a single way of
running a layer. The tensor-core datapath, the weight-only dequantisation
kernels and the host-offload path are three different *engines* in the sense
this module means it: each has its own menu of numeric formats, its own
effective throughput, and its own memory pool. Choosing between them per layer
is a real degree of freedom, separate from choosing the bit width.

Moving a layer from one backend to another does not necessarily copy weights,
but it is never free. Inside the GPU the activation has to be converted between
the format the tensor core produces and the one the dequant kernel consumes,
fusion is lost and the CUDA graph is broken. Crossing to the host path is a
PCIe round trip and costs orders of magnitude more. That boundary cost is
exactly what a naive "put the cheap layers on the cheap kernel" heuristic
forgets.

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
    """One execution backend: a kernel family, its formats and its memory."""

    name: str
    supported_bits: List[int]
    # Effective throughput in giga-MACs per second, per precision. The native
    # tensor-core path is super-linear in the low-bit direction while the
    # weight-only dequant path is roughly flat, which is the whole reason a
    # mixed plan can win.
    gmacs_per_s: Dict[int, float]
    # Sustained bandwidth this backend actually gets, in GB/s.
    mem_bw_gb_s: float
    # Fixed per-layer dispatch/launch overhead in milliseconds.
    dispatch_ms: float = 0.0
    # Relative energy per MAC, normalised so that the native path at 16 bits
    # is 1.0.
    energy_per_mac: Dict[int, float] = field(default_factory=dict)
    # Whether a block placed here occupies accelerator memory. A host-offload
    # backend is not resident, so it does not count against the memory budget:
    # that is the only reason offload is ever worth its PCIe cost.
    resident: bool = True
    # Multiplier on the measured sensitivity table, per precision. Two backends
    # can run "4 bits" and still not run the same 4 bits: a hardware microscaled
    # format has a fixed block size and a fixed scale type, while a weight-only
    # dequant kernel lets you pick the group size and an asymmetric grid. 1.0
    # means "this backend uses the same grid the profiler measured", so exactly
    # one backend per bit width should be 1.0 and the others are measured
    # relative to it in Stage 1.
    quality_factor: Dict[int, float] = field(default_factory=dict)

    def supports(self, bits: int) -> bool:
        return bits in self.supported_bits


@dataclass
class DeviceProfile:
    """A named device: its backends and the cost of crossing between them."""

    name: str
    engines: List[Engine]
    # boundary_ms[(from_engine, to_engine)] per megabyte of activation moved
    # across the boundary, plus a fixed synchronisation term.
    boundary_ms_per_mb: Dict[str, float] = field(default_factory=dict)
    boundary_sync_ms: Dict[str, float] = field(default_factory=dict)
    # Accelerator memory available to the model, in megabytes. For a discrete
    # GPU this is usable VRAM, not the sticker capacity.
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
        """Every (backend, bits) pair this device can actually run."""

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

    def quality_scale(self, engine_name: str, bits: int) -> float:
        """How much worse this backend's grid is than the profiled reference.

        The sensitivity table is measured once, under one quantisation grid.
        This factor carries the fact that a different backend running the same
        nominal bit width may use a different grid and therefore lose a
        different amount. It is 1.0 by default, which reproduces the behaviour
        of a table that depends on bit width alone.
        """

        if bits >= 16:
            return 1.0
        return self.engine(engine_name).quality_factor.get(bits, 1.0)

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
        hand over. Staying on the same backend is free.
        """

        if src is None or src == dst:
            return 0.0
        key = self.boundary_key(src, dst)
        act_mb = layer.act_elems * act_bytes / 1e6
        per_mb = self.boundary_ms_per_mb.get(key, 0.0)
        sync = self.boundary_sync_ms.get(key, 0.0)
        return sync + per_mb * act_mb

    def layer_memory_mb(
        self,
        layer: LayerShape,
        bits: int,
        group_size: int = 128,
        engine_name: Optional[str] = None,
    ) -> float:
        """Accelerator memory this layer occupies under the given precision.

        ``engine_name`` matters because a block placed on a non-resident
        backend (host offload) streams its weights over the bus and therefore
        costs no VRAM. Pass ``None`` to get the resident cost regardless, which
        is what you want when you are reporting total weight bytes rather than
        peak accelerator memory.
        """

        if engine_name is not None and not self.engine(engine_name).resident:
            return 0.0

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


def load_profile(name: str, profiles_dir: str = "configs/hardware") -> DeviceProfile:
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
            resident=bool(e.get("resident", True)),
            quality_factor=_int_keys(e.get("quality_factor")),
        )
        for e in raw["engines"]
    ]
    return DeviceProfile(
        name=raw.get("name", name),
        engines=engines,
        boundary_ms_per_mb={k: float(v) for k, v in (raw.get("boundary_ms_per_mb") or {}).items()},
        boundary_sync_ms={k: float(v) for k, v in (raw.get("boundary_sync_ms") or {}).items()},
        shared_memory_mb=float(raw.get("shared_memory_mb", 4096.0)),
        notes=raw.get("notes", ""),
    )


def apply_measurements(profile: DeviceProfile, path: str) -> DeviceProfile:
    """Overlay measured numbers produced by ``scripts/measure_engines.py``.

    The measurement file only needs the fields you actually measured; anything
    missing keeps the analytic value, so you can replace the model one backend
    at a time as you get each kernel working.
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
        if "quality_factor" in e_raw:
            engine.quality_factor.update(_int_keys(e_raw["quality_factor"]))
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
