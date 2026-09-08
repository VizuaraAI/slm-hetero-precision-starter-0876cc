# CoPE: compression-aware fine-tuning with layer-to-backend precision placement

Starter repository for Jayashree's Vizuara SLM Bootcamp research project.

**The question.** One consumer GPU is not one way of running a layer. The
tensor-core datapath executes the formats the silicon implements natively
(BF16, FP8, the 4-bit microscaled format) and is the fastest path, but its
format menu is fixed. Weight-only dequantisation kernels of the GPTQ, AWQ and
Marlin family are slightly slower per layer but let you choose the group size
and reach 3 bits, which the tensor core cannot express at all. And any block
whose weights will not fit in VRAM can be streamed from host memory over PCIe.
Standard practice compresses a small language model to one uniform precision
and runs every layer through one of these paths. Does assigning different
layers to different precisions on different execution backends of the same GPU,
and then fine-tuning the model so it knows about that assignment, beat the
standard approach?

**The method, in three stages.**

1. **Profile.** Measure, per transformer block and per candidate precision, how
   much quality is lost. Two estimators: a direct one (exact, slower) and a
   Fisher proxy (one backward pass, fast enough to re-run mid-training).
2. **Assign.** Combine that table with a cost model of your GPU: per-backend,
   per-precision latency, the VRAM each block occupies, and an explicit
   boundary cost for the format conversion, the lost fusion and the broken CUDA
   graph you pay when consecutive blocks run through different kernel families
   (and for the PCIe round trip when one of them is offloaded to the host).
   Solve the joint assignment with a dynamic program over the chain of blocks.
   Because a transformer is a chain, this is exact, not a heuristic search.
3. **Fine-tune.** Train LoRA adapters with every block fake-quantised at exactly
   its assigned precision, distilling from the BF16 reference, with an extra
   consistency loss at the blocks where the plan crosses backends. Re-solve
   once, half way through, because adapters change which layers are sensitive.

The paper draft in `../paper/` already has the structure, the baselines and the
table this repository is designed to fill in.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. The default config targets one CUDA GPU with 16 GB of
VRAM, which is what this project is sized for: a 0.5B model profiles in minutes
rather than the best part of an hour, and the whole pipeline including
fine-tuning fits in the card. If you ever need to fall back to CPU, set
`--set model.device=cpu --set model.dtype=float32` and expect the `profile`
stage to take roughly an hour instead of a few minutes.

No data is stored in this repository. Every loader downloads a public dataset
from the Hugging Face hub on first use.

---

## The first three things to run

### 1. Solve a plan without downloading anything (about 2 seconds)

```bash
python -m src.cli plan-only
```

This exercises the cost model and the solver against a stylised sensitivity
curve and the `rtx5070_16gb` profile. You should see the first seven and last
seven blocks kept on the tensor-core path (`TCORE`) at 8 bits, the middle ten
pushed onto the weight-only path (`WONLY`) at 4 bits, two backend boundaries,
and the dynamic program beating the greedy baseline by a wide margin on quality
loss (about 2.6 against 11.2). If you loosen `hardware.latency_budget_ms` the
solver will correctly hand back higher precision on one backend, which is a
good sanity check that it is not producing heterogeneity for its own sake.

Try changing the budgets and watching the plan move:

```bash
python -m src.cli plan-only --set hardware.latency_budget_ms=0.50
python -m src.cli plan-only --set hardware.profile=single_backend
python -m src.cli plan-only --set hardware.memory_budget_mb=120
```

The first tightens the latency budget and pushes the whole chain onto the
weight-only path at 4 and 3 bits. The second removes every backend but the
tensor core, and the heterogeneity disappears: that is the "mixed precision,
single backend" baseline of the paper. The third squeezes VRAM hard enough that
the solver starts offloading blocks to `HOST`, and the PCIe cost blows the
latency budget: offload is a capacity valve, not a speed option, and the solver
says so.

### 2. Check the model wires up (about 1 minute, downloads ~1 GB)

```bash
python -m src.cli inspect
```

Prints the block list it found, how many linear layers were wrapped for
fake quantisation, and the backends in your hardware profile. If it cannot find
the transformer blocks, add your model's attribute path to `_BLOCK_PATHS` in
`src/models.py`; that is the one place a new model family usually needs a line.

### 3. Measure real sensitivity (a few minutes on the GPU)

```bash
python -m src.cli profile
```

Writes `runs/<name>/sensitivity_direct.json` and `sensitivity_fisher.json`, and
prints the Spearman correlation between them. That correlation is your first
real result: if it is high, the cheap proxy is good enough to re-solve inside
the training loop, and you can say so in the paper.

Then the rest of the pipeline:

```bash
python -m src.cli assign      # solve the plan, plus the single-backend baseline
python -m src.cli finetune    # compression-aware fine-tuning under the plan
python -m src.cli evaluate    # perplexity, task accuracy, modelled cost
```

Or all of it at once:

```bash
./scripts/run_pipeline.sh
```

---

## Layout

```
configs/
  default.yaml                    one run, fully specified
  hardware/
    rtx5070_16gb.yaml             TCORE + WONLY + HOST, 16 GB VRAM, illustrative
    no_host_offload.yaml          the two on-GPU backends only, for the ablation
    single_backend.yaml           tensor core only, for the single-backend control
src/
  config.py       typed config, YAML plus --set overrides
  quant.py        fake quantisation, straight-through estimator, QuantLinear
  hardware.py     per-backend cost model: latency, VRAM, boundary costs
  sensitivity.py  direct and Fisher per-layer, per-precision sensitivity
  assign.py       the chain DP, the budgets, and the baseline planners
  data.py         calibration, perplexity, multiple choice, instruction data
  models.py       loading, block enumeration, applying a plan to a model
  finetune.py     LoRA, distillation, boundary loss, two-stage re-solve
  evaluate.py     quality and cost, and LaTeX rows for the paper table
  cli.py          the six commands above
scripts/
  run_pipeline.sh      all stages in order
  sweep_budget.sh      one plan per latency budget, for the frontier plot
  measure_engines.py   measure your own device, write a profile overlay
experiments/
  log_template.md      one row per run, columns match the paper's table
```

---

## Replacing the hardware profile with your own measurements

`configs/hardware/rtx5070_16gb.yaml` is illustrative, not measured. Say so in
the paper until you have replaced it. Because everything runs on one machine,
you can measure most of it yourself:

```bash
python scripts/measure_engines.py --out configs/hardware/measured.yaml
```

That gets you BF16 throughput, VRAM bandwidth, PCIe bandwidth, dispatch
overhead, and the two boundary costs, all on your own card. What it cannot get
is the throughput of a low-bit kernel you have not installed yet, so the 8, 4
and 3-bit rows are extrapolated from the BF16 measurement and marked `TODO` in
the file it writes. Replace each one as you get the matching kernel running.
Then set:

```yaml
hardware:
  use_measured_costs: true
  measured_costs_path: configs/hardware/measured.yaml
```

Nothing else changes. Every table you produce should say whether its cost
columns are measured or modelled.

One number the script deliberately does not touch is `quality_factor`. That is
not a hardware property: it is how much more a given backend's grid costs you
at the same nominal bit width, and it comes out of Stage 1, by running the
sensitivity profiler once per backend grid. The weight-only grid is the default
(`group_size: 128`, asymmetric per channel), and the tensor core's block-scaled
format is approximated by a small symmetric group:

```bash
python -m src.cli profile --set name=sens_wonly
python -m src.cli profile --set name=sens_tcore \
  --set quant.group_size=16 --set quant.weight_symmetric=true
```

The ratio of the two tables, per bit width, is your measured `quality_factor`.
Until you have done that in week 3, the values in the base profile are guesses
and the paper must say so.

---

## Where this is going

The eight-week plan is in the kit's roadmap. The short version: profile and
solver by week 4, compression-aware fine-tuning by week 5, main results and
ablations by week 7, and a six-page submission by week 8. Fill in
`experiments/log_template.md` as you go and the paper's table fills itself in.
