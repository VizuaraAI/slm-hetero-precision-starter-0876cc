# Experiment log

One row per run. The columns are deliberately the same as Table 1 in
`paper/main.tex`, so filling this in fills in the paper. Copy the block at the
bottom for each new experiment and never delete a row, including the ones that
failed: a table of things that did not work is the fastest way to write an
honest limitations section, and it stops you repeating a dead end in week 6
that you already tried in week 2.

Run `python -m src.cli evaluate` and it writes `runs/<name>/results.json` plus
`runs/<name>/results_table.tex`. The numbers below come straight from there.

---

## Main results table

Quality columns are measured. Cost columns are modelled from the hardware
profile unless the row says `measured`. Keep that distinction visible: on this
project most of the profile becomes measurable once `scripts/measure_engines.py`
has run, so the honest label should improve week by week rather than stay at
`modelled`.

| Run name | Method | Model | Profile | Avg bits | WikiText-2 ppl | Mean task acc (%) | Latency (ms/tok) | Memory (MB) | Boundaries | Cost source | Date |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | BF16, single backend | Qwen2.5-0.5B | rtx5070_16gb | 16.00 | | | | | 0 | modelled | |
| | Uniform INT8, single backend | Qwen2.5-0.5B | rtx5070_16gb | 8.00 | | | | | 0 | modelled | |
| | Uniform INT4, GPTQ | Qwen2.5-0.5B | rtx5070_16gb | 4.00 | | | | | 0 | modelled | |
| | Uniform INT4 + QLoRA | Qwen2.5-0.5B | rtx5070_16gb | 4.00 | | | | | 0 | modelled | |
| | Mixed precision, single backend | Qwen2.5-0.5B | single_backend | | | | | | 0 | modelled | |
| | Multi-backend, uniform precision | Qwen2.5-0.5B | rtx5070_16gb | 4.00 | | | | | | modelled | |
| | CoPE, no fine-tuning | Qwen2.5-0.5B | rtx5070_16gb | | | | | | | modelled | |
| | **CoPE (ours)** | Qwen2.5-0.5B | rtx5070_16gb | | | | | | | modelled | |

## Ablations

Maps to Figure 2(b). Each row changes exactly one thing from the CoPE row above.

| Run name | Ablation | What changed | Mean task acc (%) | Delta vs full | Latency (ms/tok) | Notes |
|---|---|---|---|---|---|---|
| | full | nothing | | reference | | |
| | no boundary cost | solved with the boundary term at zero, scored under the true cost model | | | | |
| | no re-assignment | `finetune.reassign_at_fraction: null` | | | | |
| | no distillation | `finetune.distill_alpha: 0` | | | | |
| | no boundary loss | `finetune.boundary_beta: 0` | | | | |
| | uniform placement | every block on the fastest backend | | | | |
| | no host offload | `hardware.profile: no_host_offload` | | | | |
| | measured quality_factor | Stage 1 re-run per backend grid, not the guessed values | | | | |

## Sensitivity estimator check

| Run name | Model | Spearman(direct, Fisher) | Blocks where the two disagree on the argmin | Quality loss, plan from direct | Quality loss, plan from Fisher |
|---|---|---|---|---|---|
| | | | | | |

## Budget sweep

Fills Figure 2(a). One row per latency budget from `scripts/sweep_budget.sh`.

| Budget (ms/tok) | Avg bits | Achieved latency | Quality loss | Backend histogram | Boundaries | Feasible |
|---|---|---|---|---|---|---|
| 0.45 | | | | | | |
| 0.50 | | | | | | |
| 0.55 | | | | | | |
| 0.65 | | | | | | |
| 0.75 | | | | | | |
| 0.90 | | | | | | |

---

## Run entry template

Copy this block per run.

### Run: `<name>`

- **Date:**
- **Commit:**
- **Command:** `python -m src.cli ... --set ...`
- **Config diff from `configs/default.yaml`:**
- **Hypothesis (write this BEFORE you look at the result):**
- **Result:**
- **Did it match the hypothesis? If not, what is the most likely explanation?**
- **Plan the solver returned** (paste the `plan.table()` output or the backend histogram):
- **Wall-clock cost:**
- **Goes into which part of the paper:**
- **Next action:**

---

## Things that did not work

Keep this. It becomes Section 8 of the paper and it saves you from repeating
yourself.

| Date | What I tried | What happened | Why I think it happened | Worth revisiting? |
|---|---|---|---|---|
| | | | | |
