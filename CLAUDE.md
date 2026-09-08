# Instructions for the coding agent

You are working with Jayashree on a research project for the Vizuara SLM
Bootcamp. Read this file before touching anything. The target is a six-page
workshop submission in about eight weeks, so the bar is "correct, measured and
defensible", not "feature complete".

## The research question

Does assigning different transformer blocks of a small language model to
different numeric precisions on different execution backends of a single
consumer GPU (the native tensor-core datapath, weight-only dequantisation
kernels, and host offload over PCIe), and then fine-tuning the model under that
assignment, beat the standard approach of one uniform precision on one backend?

The target device is one NVIDIA RTX 5070 class board with 16 GB of VRAM. There
is no second chip and no NPU: the degrees of freedom are the numeric format and
the kernel family, both of which live on the same card.

The method is called CoPE. Three stages: profile per-layer sensitivity, solve
the layer-to-backend precision assignment exactly, fine-tune under the plan.

## What makes this novel, and what would destroy the novelty

The contribution is the **joint** decision plus the fine-tuning. Prior work does
one half or the other:

- HAWQ, HAQ, APTQ: mixed precision, one execution path.
- PowerInfer-2, HeteroInfer, mllm-NPU: heterogeneous placement across physical
  engines, model taken as given, no fine-tuning against the placement.
- LLM-PQ: joint partition and bit width, but across a datacenter cluster, not
  within one accelerator, and again without compression-aware fine-tuning.

So: **never quietly drop the boundary cost, the fine-tuning stage, or the
single-backend and uniform-precision ablations.** Those three are what separate
this from existing work. If a change would make the paper indistinguishable
from one of the above, say so before making it.

## Ground rules

1. **Never invent a number.** If a result is not measured, it is a placeholder
   and must be written `XX.X`. Say clearly whether a cost column is measured or
   modelled. The default hardware profile is illustrative, not measured; do not
   let it be presented as real. The `quality_factor` entries are the weakest
   guesses in the file: they are Stage 1 measurements, not hardware specs, and
   until week 3 replaces them nothing that depends on them is a result.
2. **The negative result is publishable.** If the boundary cost on this card
   swamps what the backend choice saves, the solver will return an almost
   single-backend plan and CoPE will collapse onto the mixed-precision
   baseline. On one GPU that outcome is genuinely likely, and it is a real
   measurement about the hardware. Do not tune the profile until the answer
   looks good.
3. **One change per experiment.** Every run gets a row in
   `experiments/log_template.md`, including runs that failed, with the
   hypothesis written down before the result.
4. **Prefer measurement over cleverness.** A simple exact solver with a
   defensible cost model beats a learned controller nobody can audit. The DP is
   exact because a transformer is a chain; keep it that way. If someone
   proposes reinforcement learning or evolutionary search for the assignment,
   push back: the chain structure makes it unnecessary.
5. **No em dashes in any prose you write** (repo docs or paper). Use commas,
   colons, parentheses or semicolons.

## Layout

- `src/config.py` typed config. Add a field here before you use it anywhere.
- `src/quant.py` fake quantisation. `QuantLinear.spec` can be changed at any
  time, which is what makes profiling and mid-training re-solving cheap.
- `src/hardware.py` the per-backend cost model. Latency is
  `max(compute, bandwidth) + dispatch`; boundaries cost
  `sync + per_mb * activation_mb`. Two fields carry the single-device framing:
  `resident` (a block on a non-resident backend costs no VRAM, which is what
  makes host offload worth its PCIe cost) and `quality_factor` (two backends
  can both run "4 bits" without running the same 4 bits).
- `src/assign.py` the chain DP, plus `uniform_plan`, `sensitivity_only_plan`
  and `greedy_plan`, which are the paper's baselines. Keep them working.
- `src/sensitivity.py` direct and Fisher estimators, and the rank correlation
  between them.
- `src/finetune.py` LoRA, distillation from a BF16 teacher realised by
  temporarily setting all blocks to 16 bits (`TeacherContext`), boundary loss,
  and the mid-training re-solve.
- `src/evaluate.py` quality and cost, plus `render_latex_rows` which emits rows
  for the paper's table directly.
- `src/cli.py` the commands. Every new capability should be reachable from here.

## Conventions

- Python 3.10+, standard library plus PyTorch, transformers, datasets, PyYAML.
- Heavy imports (`transformers`, `datasets`) go **inside functions**, so the
  light modules stay importable on a machine with only torch and numpy. Do not
  move them to module scope.
- Type hints on public functions. Docstrings that explain *why*, not *what*.
- No new dependency without a one-line justification in `requirements.txt`.
- Config-driven: no magic constants in the middle of a function. If you need a
  knob, add it to `src/config.py` and to `configs/default.yaml`.
- Deterministic where possible: seeds come from `cfg.finetune.seed`.

## Before you say a change works

Run these, in this order:

```bash
python -m compileall -q src scripts        # syntax
python -m src.cli plan-only                # solver end to end, ~2 seconds
python -m src.cli inspect                  # model wiring, if you touched models/quant
```

If you touched `src/assign.py`, check that `plan-only` still shows the DP
beating the greedy baseline on quality loss. If you touched `src/quant.py`,
check that setting a block to 4 bits actually changes the model's output and
that gradients still flow through the straight-through estimator.

## Current state and next steps

Working: config, fake quantisation, cost model, exact solver, both sensitivity
estimators, LoRA fine-tuning with distillation and boundary loss, evaluation,
CLI. `plan-only` runs green.

Not done yet, roughly in order:

1. Run `profile` on the real model and check that the measured sensitivity has
   the expected shape (ends sensitive, middle flat). If it does not, that is
   itself a finding worth a paragraph.
2. Report the Spearman correlation between the direct and Fisher tables. This
   justifies using the proxy inside the training loop.
3. Add the GPTQ and AWQ baselines. Use the published implementations rather
   than reimplementing them, and cite them.
4. Replace the hardware profile with measurements from the target device
   (`scripts/measure_engines.py` measures BF16 throughput, VRAM and PCIe
   bandwidth, dispatch and both boundary costs; the low-bit rows need the
   matching kernel installed before they mean anything).
   Then measure `quality_factor` by re-running Stage 1 once per backend grid.
5. Run the budget sweep to produce the frontier for Figure 2(a).
6. Run the ablation grid for Figure 2(b): no boundary cost, no re-assignment,
   no distillation, uniform placement, no host offload.
7. Second model (Llama-3.2-1B) to show the plan shape is not one model's quirk.

## Things to push back on

- "The card has 16 GB, so let us just use a bigger model." The project is about
  small language models on device. A 7B model does not fit the story or the
  eight weeks, and the VRAM headroom is what makes the fine-tuning stage
  comfortable rather than an invitation to scale up.
- "Let us skip the ablations and report the headline number." The ablations are
  the contribution; without them the reader cannot tell whether the gain came
  from mixed precision or from heterogeneity.
- "The default profile shows a big win, ship it." The default profile is made
  up. A win on made-up hardware is not a result.
- "There is only one GPU, so there is no placement problem." There is: the
  tensor-core path and the weight-only path are different kernel families with
  different format menus and different accuracy at the same bit width, and
  host offload is a third option with its own memory behaviour. If the
  measurements end up showing that the choice does not matter on this card,
  that is the finding, and it gets reported rather than hidden.
