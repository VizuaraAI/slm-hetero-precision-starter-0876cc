# CoPE: compression-aware fine-tuning with layer-to-engine precision placement

Starter repository for Jayashree's Vizuara SLM Bootcamp research project.

**The question.** A modern system-on-chip has a CPU, a GPU and an NPU sharing
one physical memory pool, and each engine is fast at different numeric
precisions. Standard practice compresses a small language model to one uniform
precision and runs every layer on one engine. Does assigning different layers to
different precisions on different engines, and then fine-tuning the model so it
knows about that assignment, beat the standard approach?

**The method, in three stages.**

1. **Profile.** Measure, per transformer block and per candidate precision, how
   much quality is lost. Two estimators: a direct one (exact, slower) and a
   Fisher proxy (one backward pass, fast enough to re-run mid-training).
2. **Assign.** Combine that table with a cost model of your chip: per-engine,
   per-precision latency, plus an explicit boundary cost for the re-tiling,
   dtype conversion and queue synchronisation you still pay when execution
   crosses engines, even though shared memory means no weight is copied. Solve
   the joint assignment with a dynamic program over the chain of blocks. Because
   a transformer is a chain, this is exact, not a heuristic search.
3. **Fine-tune.** Train LoRA adapters with every block fake-quantised at exactly
   its assigned precision, distilling from the FP16 reference, with an extra
   consistency loss at the blocks where the plan crosses engines. Re-solve once,
   half way through, because adapters change which layers are sensitive.

The paper draft in `../paper/` already has the structure, the baselines and the
table this repository is designed to fill in.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. A GPU is nice but not required: the default config is
sized for a laptop CPU, and the whole first stage runs on a 0.5B model.

No data is stored in this repository. Every loader downloads a public dataset
from the Hugging Face hub on first use.

---

## The first three things to run

### 1. Solve a plan without downloading anything (about 2 seconds)

```bash
python -m src.cli plan-only
```

This exercises the cost model and the solver against a stylised sensitivity
curve and a generic SoC profile. You should see the middle blocks pushed onto
the NPU at 8 bits while the first and last blocks stay on the GPU at 16 bits,
two engine boundaries, and the dynamic program beating the greedy baseline. If
you loosen `hardware.latency_budget_ms` the solver will correctly hand back
plain FP16 on one engine, which is a good sanity check that it is not just
producing heterogeneity for its own sake.

Try changing the budget and watching the plan move:

```bash
python -m src.cli plan-only --set hardware.latency_budget_ms=6
python -m src.cli plan-only --set hardware.profile=gpu_only
```

### 2. Check the model wires up (about 2 minutes, downloads ~1 GB)

```bash
python -m src.cli inspect
```

Prints the block list it found, how many linear layers were wrapped for
fake quantisation, and the engines in your hardware profile. If it cannot find
the transformer blocks, add your model's attribute path to `_BLOCK_PATHS` in
`src/models.py`; that is the one place a new model family usually needs a line.

### 3. Measure real sensitivity (about 20 to 60 minutes on CPU)

```bash
python -m src.cli profile
```

Writes `runs/<name>/sensitivity_direct.json` and `sensitivity_fisher.json`, and
prints the Spearman correlation between them. That correlation is your first
real result: if it is high, the cheap proxy is good enough to re-solve inside
the training loop, and you can say so in the paper.

Then the rest of the pipeline:

```bash
python -m src.cli assign      # solve the plan, plus the single-engine baseline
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
    generic_unified_soc.yaml      CPU + GPU + NPU, shared memory, illustrative numbers
    gpu_only.yaml                 single-engine control, for the ablation
src/
  config.py       typed config, YAML plus --set overrides
  quant.py        fake quantisation, straight-through estimator, QuantLinear
  hardware.py     SoC cost model: per-engine latency, memory, boundary costs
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

## Replacing the hardware profile with your own chip

`configs/hardware/generic_unified_soc.yaml` is illustrative, not measured. Say
so in the paper until you have replaced it. To measure what you can:

```bash
python scripts/measure_engines.py --out configs/hardware/measured.yaml
```

That gets you FP16 throughput, memory bandwidth and dispatch overhead for every
device PyTorch can see. It cannot reach the NPU or any real low-bit kernel, so
the file it writes marks exactly which entries you have to fill in from your
vendor's profiler (QNN for Qualcomm, OpenVINO for Intel, CoreML for Apple).
Then set:

```yaml
hardware:
  use_measured_costs: true
  measured_costs_path: configs/hardware/measured.yaml
```

Nothing else changes. Every table you produce should say whether its cost
columns are measured or modelled.

---

## Where this is going

The eight-week plan is in the kit's roadmap. The short version: profile and
solver by week 4, compression-aware fine-tuning by week 5, main results and
ablations by week 7, and a six-page submission by week 8. Fill in
`experiments/log_template.md` as you go and the paper's table fills itself in.
