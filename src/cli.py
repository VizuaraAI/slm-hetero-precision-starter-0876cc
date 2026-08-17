"""Command line entry points.

    python -m src.cli inspect   --config configs/default.yaml
    python -m src.cli profile   --config configs/default.yaml
    python -m src.cli assign    --config configs/default.yaml
    python -m src.cli finetune  --config configs/default.yaml
    python -m src.cli evaluate  --config configs/default.yaml
    python -m src.cli plan-only --config configs/default.yaml   # no model needed

Every command takes ``--set section.field=value`` overrides, so you can sweep
without editing YAML:

    python -m src.cli assign --set hardware.latency_budget_ms=12
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import List, Optional

from src import assign as assign_mod
from src.assign import Plan, SensitivityTable
from src.config import RunConfig, load_config
from src.hardware import apply_measurements, layer_shapes_from_dims, load_profile


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _out_dir(cfg: RunConfig) -> pathlib.Path:
    path = pathlib.Path(cfg.finetune.save_dir) / cfg.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _profile(cfg: RunConfig):
    profile = load_profile(cfg.hardware.profile, cfg.hardware.profiles_dir)
    if cfg.hardware.use_measured_costs:
        if not cfg.hardware.measured_costs_path:
            raise ValueError("hardware.use_measured_costs is on but no path is set")
        profile = apply_measurements(profile, cfg.hardware.measured_costs_path)
    return profile


def _load_model(cfg: RunConfig):
    from src.models import BlockPrecisionSetter, load_model

    model, tokenizer, wrapped = load_model(cfg.model, cfg.quant)
    setter = BlockPrecisionSetter(model, cfg.quant)
    print(f"[cli] wrapped {len(wrapped)} linear layers across {len(setter.names)} blocks")
    return model, tokenizer, setter


def _shapes(cfg: RunConfig, model=None, setter=None):
    from src.hardware import layer_shapes_from_model

    if model is not None and setter is not None:
        return layer_shapes_from_model(model, setter.names)
    raise ValueError("shapes need a loaded model, or use the plan-only command")


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def cmd_inspect(cfg: RunConfig) -> None:
    from src.models import describe

    model, _tokenizer, setter = _load_model(cfg)
    print(describe(model))
    print()
    profile = _profile(cfg)
    print(f"[cli] profile '{profile.name}' engines: {profile.engine_names}")
    for engine in profile.engines:
        print(f"  {engine.name}: bits={engine.supported_bits} bw={engine.mem_bw_gb_s} GB/s")
    shapes = _shapes(cfg, model, setter)
    print(f"[cli] block 0: {shapes[0].params / 1e6:.2f}M quantisable params")


def cmd_profile(cfg: RunConfig) -> None:
    from src.data import calibration_batches
    from src.sensitivity import profile_direct, profile_fisher, rank_correlation, summarise

    model, tokenizer, setter = _load_model(cfg)
    batches = calibration_batches(
        cfg.data, tokenizer, cfg.model.max_seq_len, cfg.model.device, cfg.finetune.seed
    )
    print(f"[cli] {len(batches)} calibration windows of {cfg.model.max_seq_len} tokens")

    direct = profile_direct(model, setter, batches, cfg.quant.candidate_bits)
    fisher = profile_fisher(
        model, setter, batches, cfg.quant.candidate_bits, group_size=cfg.quant.group_size
    )

    out = _out_dir(cfg)
    direct.save(out / "sensitivity_direct.json")
    fisher.save(out / "sensitivity_fisher.json")
    print()
    print(summarise(direct))
    print(f"\n[cli] Spearman(direct, fisher) = {rank_correlation(direct, fisher):.3f}")
    print(f"[cli] wrote {out}/sensitivity_direct.json")


def cmd_assign(cfg: RunConfig) -> None:
    model, _tokenizer, setter = _load_model(cfg)
    shapes = _shapes(cfg, model, setter)
    profile = _profile(cfg)

    out = _out_dir(cfg)
    sens_path = out / "sensitivity_direct.json"
    if not sens_path.exists():
        raise FileNotFoundError(f"run `profile` first: {sens_path} is missing")
    sens = SensitivityTable.load(sens_path)

    plan = assign_mod.solve(
        shapes,
        profile,
        sens,
        cfg.quant.candidate_bits,
        latency_budget_ms=cfg.hardware.latency_budget_ms,
        memory_budget_mb=cfg.hardware.memory_budget_mb,
        boundary_quality_weight=cfg.assign.boundary_quality_weight,
        pinned_fp16_layers=cfg.assign.pinned_fp16_layers,
        group_size=cfg.quant.group_size,
        lambda_steps=cfg.assign.lambda_steps,
        lambda_max=cfg.assign.lambda_max,
    )
    plan.save(out / "plan.json")

    print(plan.table())
    print()
    print(f"feasible          {plan.feasible}")
    print(f"avg bits          {plan.avg_bits:.2f}")
    print(f"latency (ms/tok)  {plan.latency_ms:.2f}  (boundary {plan.boundary_ms:.2f})")
    print(f"memory (MB)       {plan.memory_mb:.1f}")
    print(f"engines           {plan.engine_histogram()}  boundaries {plan.n_boundaries}")

    # The two baselines that matter most, solved from the same sensitivity table.
    best_engine = max(profile.engines, key=lambda e: max(e.gmacs_per_s.values(), default=0.0)).name
    single = assign_mod.sensitivity_only_plan(
        shapes,
        profile,
        sens,
        cfg.quant.candidate_bits,
        engine=best_engine,
        latency_budget_ms=cfg.hardware.latency_budget_ms,
        memory_budget_mb=cfg.hardware.memory_budget_mb,
        group_size=cfg.quant.group_size,
    )
    single.save(out / "plan_single_engine.json")
    print(
        f"\n[baseline] mixed precision on {best_engine} only: "
        f"loss {single.quality_loss:.4f} vs CoPE {plan.quality_loss:.4f}"
    )


def cmd_finetune(cfg: RunConfig) -> None:
    from src.data import n_sft_batches, sft_batches
    from src.finetune import add_lora, save_adapters, train
    from src.models import freeze_base_weights

    model, tokenizer, setter = _load_model(cfg)
    shapes = _shapes(cfg, model, setter)
    profile = _profile(cfg)

    out = _out_dir(cfg)
    plan = Plan.load(out / "plan.json")
    sens = SensitivityTable.load(out / "sensitivity_direct.json")

    freeze_base_weights(model)
    added = add_lora(model, cfg.finetune.lora_rank, cfg.finetune.lora_alpha, cfg.finetune.lora_dropout)
    print(f"[cli] added {len(added)} LoRA adapters")

    steps_per_epoch = n_sft_batches(cfg.data, cfg.finetune.batch_size) // cfg.finetune.grad_accum
    total_steps = max(1, steps_per_epoch * cfg.finetune.epochs)

    def batches_fn(epoch: int):
        return sft_batches(
            cfg.data,
            tokenizer,
            cfg.model.max_seq_len,
            cfg.finetune.batch_size,
            cfg.model.device,
            seed=cfg.finetune.seed + epoch,
        )

    def reassign_fn(current_model):
        from src.data import calibration_batches
        from src.sensitivity import profile_fisher

        batches = calibration_batches(
            cfg.data, tokenizer, cfg.model.max_seq_len, cfg.model.device, cfg.finetune.seed
        )
        fresh = profile_fisher(
            current_model,
            setter,
            batches[:16],
            cfg.quant.candidate_bits,
            group_size=cfg.quant.group_size,
            progress=False,
        )
        return assign_mod.solve(
            shapes,
            profile,
            fresh,
            cfg.quant.candidate_bits,
            latency_budget_ms=cfg.hardware.latency_budget_ms,
            memory_budget_mb=cfg.hardware.memory_budget_mb,
            boundary_quality_weight=cfg.assign.boundary_quality_weight,
            pinned_fp16_layers=cfg.assign.pinned_fp16_layers,
            group_size=cfg.quant.group_size,
        )

    state = train(
        model,
        setter,
        plan,
        batches_fn,
        cfg,
        reassign_fn=reassign_fn if cfg.finetune.reassign_at_fraction else None,
        total_steps=total_steps,
    )

    save_adapters(model, out / "adapters.pt")
    (out / "train_history.json").write_text(json.dumps(state.history, indent=2), encoding="utf-8")
    cfg.save(out / "config.json")
    print(f"[cli] {state.step} optimiser steps, adapters written to {out}/adapters.pt")
    _ = sens  # kept loaded so a re-solve can reuse it without another profile pass


def cmd_evaluate(cfg: RunConfig) -> None:
    from src.data import load_mc_task, perplexity_windows
    from src.evaluate import evaluate_plan, render_latex_rows, render_table, save_results
    from src.finetune import add_lora, load_adapters
    from src.models import freeze_base_weights

    model, tokenizer, setter = _load_model(cfg)
    shapes = _shapes(cfg, model, setter)
    profile = _profile(cfg)
    out = _out_dir(cfg)

    adapters = out / "adapters.pt"
    if adapters.exists():
        freeze_base_weights(model)
        add_lora(model, cfg.finetune.lora_rank, cfg.finetune.lora_alpha, 0.0)
        load_adapters(model, adapters)
        print("[cli] loaded fine-tuned adapters")

    windows = perplexity_windows(cfg.data, tokenizer, cfg.model.max_seq_len, cfg.model.device)
    tasks = {t: load_mc_task(t, cfg.data.task_samples) for t in cfg.data.tasks}
    print(f"[cli] {len(windows)} perplexity windows, tasks: {[(k, len(v)) for k, v in tasks.items()]}")

    sens = SensitivityTable.load(out / "sensitivity_direct.json")
    fastest = min(profile.engines, key=lambda e: e.dispatch_ms).name

    to_run = [
        ("FP16, single engine", assign_mod.uniform_plan(shapes, profile, sens, 16, fastest, cfg.quant.group_size)),
        ("Uniform INT8, single engine", assign_mod.uniform_plan(shapes, profile, sens, 8, fastest, cfg.quant.group_size)),
        ("CoPE (ours)", Plan.load(out / "plan.json")),
    ]
    single_engine = out / "plan_single_engine.json"
    if single_engine.exists():
        to_run.insert(2, ("Mixed precision, single engine", Plan.load(single_engine)))

    results = [
        evaluate_plan(
            name, model, tokenizer, setter, plan, shapes, profile, windows, tasks, cfg.model.device
        )
        for name, plan in to_run
    ]

    print()
    print(render_table(results))
    save_results(results, out / "results.json")
    (out / "results_table.tex").write_text(render_latex_rows(results), encoding="utf-8")
    print(f"\n[cli] wrote {out}/results.json and {out}/results_table.tex")


def cmd_plan_only(cfg: RunConfig) -> None:
    """Solve a plan from analytic shapes and a synthetic sensitivity table.

    Useful on day one: it exercises the cost model and the solver end to end
    without downloading a single model weight.
    """

    profile = _profile(cfg)
    n_layers, hidden, inter, heads = 24, 896, 4864, 14  # Qwen2.5-0.5B geometry
    shapes = layer_shapes_from_dims(n_layers, hidden, inter, heads, n_kv_heads=2)

    # A stylised sensitivity curve standing in for a real profiling run: the
    # first and last blocks degrade sharply, the middle barely moves. That
    # shape is what the profiler usually finds on a sub-billion model, and it
    # is what gives the solver something to exploit.
    values = {}
    for i in range(n_layers):
        edge = min(i, n_layers - 1 - i) / (n_layers / 2)
        weight = math.exp(-3.2 * edge)
        values[i] = {16: 0.0, 8: 0.18 * weight, 4: 1.30 * weight, 3: 3.20 * weight}
    sens = SensitivityTable(values=values)

    plan = assign_mod.solve(
        shapes,
        profile,
        sens,
        cfg.quant.candidate_bits,
        latency_budget_ms=cfg.hardware.latency_budget_ms,
        memory_budget_mb=cfg.hardware.memory_budget_mb,
        boundary_quality_weight=cfg.assign.boundary_quality_weight,
        group_size=cfg.quant.group_size,
    )
    print(plan.table())
    print()
    print(f"feasible {plan.feasible}   avg bits {plan.avg_bits:.2f}   "
          f"latency {plan.latency_ms:.2f} ms/tok (boundary {plan.boundary_ms:.2f})   "
          f"memory {plan.memory_mb:.1f} MB")
    print(f"engines  {plan.engine_histogram()}   boundaries {plan.n_boundaries}")

    greedy = assign_mod.greedy_plan(
        shapes, profile, sens, cfg.quant.candidate_bits,
        cfg.hardware.latency_budget_ms, cfg.hardware.memory_budget_mb, cfg.quant.group_size,
    )
    print(
        f"\ngreedy baseline: loss {greedy.quality_loss:.4f} at {greedy.latency_ms:.2f} ms/tok, "
        f"DP: loss {plan.quality_loss:.4f} at {plan.latency_ms:.2f} ms/tok"
    )


COMMANDS = {
    "inspect": cmd_inspect,
    "profile": cmd_profile,
    "assign": cmd_assign,
    "finetune": cmd_finetune,
    "evaluate": cmd_evaluate,
    "plan-only": cmd_plan_only,
}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="src.cli", description=__doc__)
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="section.field=value"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    print(f"[cli] run '{cfg.name}' | model {cfg.model.name} | profile {cfg.hardware.profile}")
    COMMANDS[args.command](cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
