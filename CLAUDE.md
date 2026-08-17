# Instructions for the coding agent

You are working with Jayashree on a research project for the Vizuara SLM
Bootcamp. Read this file before touching anything. The target is a six-page
workshop submission in about eight weeks, so the bar is "correct, measured and
defensible", not "feature complete".

## The research question

Does assigning different transformer blocks of a small language model to
different numeric precisions on different engines (CPU, GPU, NPU) of a
heterogeneous shared-memory SoC, and then fine-tuning the model under that
assignment, beat the standard approach of one uniform precision on one engine?

The method is called CoPE. Three stages: profile per-layer sensitivity, solve
the layer-to-engine precision assignment exactly, fine-tune under the plan.

## What makes this novel, and what would destroy the novelty

The contribution is the **joint** decision plus the fine-tuning. Prior work does
one half or the other:

- HAWQ, HAQ, APTQ: mixed precision, one engine.
- PowerInfer-2, HeteroInfer, mllm-NPU: heterogeneous placement, model taken as
  given, no fine-tuning against the placement.
- LLM-PQ: joint partition and bit width, but across a datacenter cluster, not a
  shared-memory SoC, and again without compression-aware fine-tuning.

So: **never quietly drop the boundary cost, the fine-tuning stage, or the
single-engine and uniform-precision ablations.** Those three are what separate
this from existing work. If a change would make the paper indistinguishable
from one of the above, say so before making it.

## Ground rules

1. **Never invent a number.** If a result is not measured, it is a placeholder
   and must be written `XX.X`. Say clearly whether a cost column is measured or
   modelled. The default hardware profile is illustrative, not measured; do not
   let it be presented as real.
2. **The negative result is publishable.** If the boundary cost on the target
   chip swamps the compute saved, the solver will return an almost
   single-engine plan and CoPE will collapse onto the mixed-precision baseline.
   That is a real measurement about the chip. Do not tune the profile until the
   answer looks good.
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
- `src/hardware.py` the SoC cost model. Latency is `max(compute, bandwidth) +
  dispatch`; boundaries cost `sync + per_mb * activation_mb`.
- `src/assign.py` the chain DP, plus `uniform_plan`, `sensitivity_only_plan`
  and `greedy_plan`, which are the paper's baselines. Keep them working.
- `src/sensitivity.py` direct and Fisher estimators, and the rank correlation
  between them.
- `src/finetune.py` LoRA, distillation from an FP16 teacher realised by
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
   (`scripts/measure_engines.py` plus vendor profiler for the NPU).
5. Run the budget sweep to produce the frontier for Figure 2(a).
6. Run the ablation grid for Figure 2(b): no boundary cost, no re-assignment,
   no distillation, uniform placement, CPU+GPU only.
7. Second model (Llama-3.2-1B) to show the plan shape is not one model's quirk.

## Things to push back on

- "Let us just use a bigger model." The project is about small language models
  on device. A 7B model does not fit the story or the eight weeks.
- "Let us skip the ablations and report the headline number." The ablations are
  the contribution; without them the reader cannot tell whether the gain came
  from mixed precision or from heterogeneity.
- "The generic profile shows a big win, ship it." The generic profile is made
  up. A win on made-up hardware is not a result.
