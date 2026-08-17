"""CoPE: compression-aware fine-tuning with layer-to-engine precision placement.

Package layout:

* :mod:`src.config`      typed run configuration, loaded from ``configs/*.yaml``
* :mod:`src.quant`       fake-quantisation primitives (STE) used everywhere
* :mod:`src.hardware`    per-engine cost model for a shared-memory SoC
* :mod:`src.sensitivity` per-layer, per-precision quality sensitivity profiling
* :mod:`src.assign`      exact chain dynamic program that picks (engine, bits)
* :mod:`src.data`        calibration and evaluation data loaders
* :mod:`src.models`      model loading and transformer-block enumeration
* :mod:`src.finetune`    compression-aware fine-tuning under a fixed plan
* :mod:`src.evaluate`    perplexity, downstream accuracy, latency and memory
* :mod:`src.cli`         command line entry points

Heavy third-party imports (``transformers``, ``datasets``, ``peft``) are done
inside functions so that the light modules stay importable on a machine with
only ``torch`` and ``numpy`` installed.
"""

__version__ = "0.1.0"
