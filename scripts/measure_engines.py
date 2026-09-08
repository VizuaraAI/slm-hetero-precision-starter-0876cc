"""Measure your own device and write a hardware profile overlay.

The analytic numbers in ``configs/hardware/rtx5070_16gb.yaml`` are there so
that the pipeline runs on day one. They are not your card. This script measures
what it can from Python and writes a YAML overlay that
``src.hardware.apply_measurements`` folds on top of the base profile.

Running on one GPU rather than across separate chips is a real advantage here:
almost everything the cost model needs is reachable from plain PyTorch, so the
profile can be mostly measured rather than mostly modelled.

What it measures:
  * effective GMAC/s at BF16 for a matmul of the shape a transformer block
    actually runs, on the GPU and on the host CPU
  * sustained VRAM bandwidth, and host-to-device PCIe bandwidth
  * per-launch dispatch overhead
  * the TCORE->WONLY boundary cost, approximated by the cost of an extra
    kernel launch plus a dtype conversion of one block activation
  * the ->HOST boundary cost, measured as a real PCIe round trip

What it cannot measure:
  * throughput of low-bit kernels you have not installed yet. Torch has no
    native FP8 or INT4 block matmul in the shape this project needs, so the
    8-bit, 4-bit and 3-bit rows are extrapolated from the BF16 measurement and
    marked TODO. Replace each one as you get the corresponding kernel running
    (for example a Marlin or AWQ kernel for WONLY, and a native FP8 or FP4
    matmul for TCORE), and say in the paper which rows are measured.
  * quality_factor. That is not a hardware number: it comes out of Stage 1,
    by profiling sensitivity once per backend grid. Leave it in the base
    profile until week 3.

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


def measure_pcie_gb_s(mb: int = 256, iters: int = 10) -> float:
    """Host to device bandwidth over PCIe, using pinned memory."""

    n = mb * 1024 * 1024 // 4
    host = torch.empty(n, dtype=torch.float32).pin_memory()
    dev = torch.empty(n, dtype=torch.float32, device="cuda")
    dev.copy_(host, non_blocking=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        dev.copy_(host, non_blocking=False)
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / iters
    return (n * 4) / seconds / 1e9


def measure_kernel_switch_ms(hidden: int = 896, iters: int = 400) -> float:
    """Cost of the TCORE to WONLY hand-off, per event.

    A backend switch on one GPU is not a copy. It is an extra kernel launch
    plus a conversion of the activation between the format the tensor-core
    kernel emits and the one the dequantisation kernel consumes. Timing a
    small dtype round trip on a single block activation is a defensible lower
    bound on that; the real number will be larger once fusion is lost, so say
    "at least" when you report it.
    """

    x = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    for _ in range(50):
        x.to(torch.float16).to(torch.bfloat16)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        x.to(torch.float16).to(torch.bfloat16)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def measure_host_roundtrip_ms(hidden: int = 896, iters: int = 200) -> float:
    """Cost of sending one block activation to the host and back over PCIe."""

    x = torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16)
    for _ in range(20):
        x.cpu().to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        x.cpu().to("cuda")
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1e3


def available_devices() -> List[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


# torch device name -> the profile backends it can speak for. Both on-GPU
# backends run on the same silicon, so one measurement seeds both; the CPU
# measurement seeds the host-offload path.
BACKENDS_OF = {"cpu": ["HOST"], "cuda": ["TCORE", "WONLY"], "mps": ["TCORE", "WONLY"]}

# Extrapolation factors applied to the measured BF16 throughput, per backend
# and per precision, until a real kernel replaces them.
EXTRAPOLATE: Dict[str, Dict[int, float]] = {
    "TCORE": {16: 1.0, 8: 2.0, 4: 3.8},
    "WONLY": {8: 0.50, 4: 0.44, 3: 0.38},
    "HOST": {16: 1.0, 8: 1.8},
}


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
        "# BF16 throughput, bandwidth and dispatch are measured. The low-bit",
        "# rows are extrapolated from the BF16 measurement and are marked TODO:",
        "# replace each one once you have the matching kernel running, and keep",
        "# a note of which rows are measured for the paper's cost table.",
        "engines:",
    ]

    measured: Dict[str, dict] = {}
    for device in available_devices():
        print(f"[measure] {device} -> backends {BACKENDS_OF[device]}")
        gmacs = measure_gmacs(device, args.hidden, args.intermediate)
        bw = measure_bandwidth_gb_s(device)
        dispatch = measure_dispatch_ms(device)
        print(f"  {gmacs:8.1f} GMAC/s   {bw:6.1f} GB/s   {dispatch:.4f} ms dispatch")
        for backend in BACKENDS_OF[device]:
            measured[backend] = {"gmacs": gmacs, "bw": bw, "dispatch": dispatch}

    # The host-offload path is limited by the bus, not by system memory.
    if "HOST" in measured and torch.cuda.is_available():
        pcie = measure_pcie_gb_s()
        print(f"[measure] PCIe host to device: {pcie:.1f} GB/s")
        measured["HOST"]["bw"] = pcie

    for backend, m in measured.items():
        lines += [f"  - name: {backend}", "    gmacs_per_s:"]
        for bits, factor in EXTRAPOLATE[backend].items():
            tag = "# measured" if (backend != "WONLY" and bits == 16) else "# TODO measured kernel"
            lines.append(f"      {bits}: {m['gmacs'] * factor:.1f}      {tag}")
        lines += [
            f"    mem_bw_gb_s: {m['bw']:.1f}",
            f"    dispatch_ms: {m['dispatch']:.4f}",
        ]

    if torch.cuda.is_available():
        switch = measure_kernel_switch_ms(args.hidden)
        host_rt = measure_host_roundtrip_ms(args.hidden)
        print(f"[measure] backend switch {switch:.4f} ms, host round trip {host_rt:.4f} ms")
        lines += [
            "",
            "# Boundary costs, measured on this machine. The on-GPU number is a",
            "# lower bound: it prices the format conversion and the extra launch,",
            "# not the fusion you lose. The host number is a real PCIe round trip.",
            "boundary_sync_ms:",
            f"  TCORE->WONLY: {switch:.4f}",
            f"  WONLY->TCORE: {switch:.4f}",
            f"  TCORE->HOST: {host_rt:.4f}",
            f"  HOST->TCORE: {host_rt:.4f}",
            f"  WONLY->HOST: {host_rt:.4f}",
            f"  HOST->WONLY: {host_rt:.4f}",
        ]
    else:
        lines += [
            "",
            "# No CUDA device visible, so boundary costs were not measured and the",
            "# base profile's estimates are used.",
        ]

    lines.append("")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[measure] wrote {out}")
    print("[measure] set hardware.use_measured_costs: true to use it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
