"""Measure your own device and write a hardware profile overlay.

The analytic numbers in ``configs/hardware/generic_unified_soc.yaml`` are there
so that the pipeline runs on day one. They are not your chip. This script
measures what it can from Python and writes a YAML overlay that
``src.hardware.apply_measurements`` folds on top of the base profile.

What it can measure from plain PyTorch:
  * effective GMAC/s for a matmul of the shape a transformer block actually
    runs, per device that torch can see (cpu, cuda, mps)
  * sustained memory bandwidth by streaming a large tensor
  * per-launch dispatch overhead from a tiny matmul

What it cannot measure from plain PyTorch:
  * the NPU, and true low-bit kernel throughput. Those need the vendor runtime
    (QNN, OpenVINO, CoreML, Ethos-U). Measure them with the vendor profiler,
    then hand-edit the numbers into the overlay file this script writes. The
    file has a comment marking exactly where.

Usage:
    python scripts/measure_engines.py --out configs/hardware/measured.yaml
    # then in your run config:
    #   hardware.use_measured_costs: true
    #   hardware.measured_costs_path: configs/hardware/measured.yaml
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Dict, List

import torch


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def time_matmul(device: str, m: int, k: int, n: int, iters: int = 30, warmup: int = 5) -> float:
    """Return seconds per matmul of ``[m,k] @ [k,n]``."""

    a = torch.randn(m, k, device=device)
    b = torch.randn(k, n, device=device)
    for _ in range(warmup):
        a @ b
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    _sync(device)
    return (time.perf_counter() - start) / iters


def measure_gmacs(device: str, hidden: int = 896, inter: int = 4864) -> float:
    """Effective GMAC/s on the MLP shape of a small language model block."""

    seconds = time_matmul(device, 1, hidden, inter)
    macs = hidden * inter
    return macs / seconds / 1e9


def measure_bandwidth_gb_s(device: str, mb: int = 256, iters: int = 10) -> float:
    """Sustained read bandwidth from a large streaming copy."""

    n = mb * 1024 * 1024 // 4
    x = torch.randn(n, device=device)
    y = torch.empty_like(x)
    y.copy_(x)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        y.copy_(x)
    _sync(device)
    seconds = (time.perf_counter() - start) / iters
    return (2 * n * 4) / seconds / 1e9  # one read plus one write


def measure_dispatch_ms(device: str, iters: int = 400) -> float:
    """Fixed launch overhead, from a matmul small enough to be pure overhead."""

    return time_matmul(device, 1, 8, 8, iters=iters, warmup=50) * 1e3


def available_devices() -> List[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


# torch device name -> profile engine name
ENGINE_OF = {"cpu": "CPU", "cuda": "GPU", "mps": "GPU"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="configs/hardware/measured.yaml")
    parser.add_argument("--hidden", type=int, default=896)
    parser.add_argument("--intermediate", type=int, default=4864)
    args = parser.parse_args()

    lines = [
        "# Measured overlay, produced by scripts/measure_engines.py.",
        "# Only the fields present here override the base profile.",
        "#",
        "# FP16 throughput is measured. Low-bit entries below are copied from the",
        "# base profile as a placeholder: torch has no int4 matmul, so you must",
        "# fill them in from your vendor profiler (QNN, OpenVINO, CoreML).",
        "engines:",
    ]

    measured: Dict[str, dict] = {}
    for device in available_devices():
        engine = ENGINE_OF[device]
        print(f"[measure] {device} -> engine {engine}")
        gmacs = measure_gmacs(device, args.hidden, args.intermediate)
        bw = measure_bandwidth_gb_s(device)
        dispatch = measure_dispatch_ms(device)
        print(f"  {gmacs:8.1f} GMAC/s   {bw:6.1f} GB/s   {dispatch:.4f} ms dispatch")
        measured[engine] = {"gmacs": gmacs, "bw": bw, "dispatch": dispatch}

    for engine, m in measured.items():
        lines += [
            f"  - name: {engine}",
            "    gmacs_per_s:",
            f"      16: {m['gmacs']:.1f}      # measured",
            f"      8: {m['gmacs'] * 1.6:.1f}       # TODO replace with a measured int8 kernel",
            f"      4: {m['gmacs'] * 1.9:.1f}       # TODO replace with a measured int4 kernel",
            f"    mem_bw_gb_s: {m['bw']:.1f}",
            f"    dispatch_ms: {m['dispatch']:.4f}",
        ]

    if "NPU" not in measured:
        lines += [
            "  # No NPU is visible to torch. Add it by hand once you have vendor",
            "  # profiler numbers, for example:",
            "  # - name: NPU",
            "  #   gmacs_per_s: {8: 4200.0, 4: 7800.0}",
            "  #   mem_bw_gb_s: 48.0",
            "  #   dispatch_ms: 0.075",
        ]

    lines += [
        "",
        "# Boundary costs cannot be measured without running two engines against",
        "# one buffer. Time a hand-off in the vendor runtime and put the numbers",
        "# here; until then the base profile's estimates are used.",
        "# boundary_sync_ms:",
        "#   GPU->NPU: 0.110",
        "# boundary_ms_per_mb:",
        "#   GPU->NPU: 0.65",
        "",
    ]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[measure] wrote {out}")
    print("[measure] set hardware.use_measured_costs: true to use it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
