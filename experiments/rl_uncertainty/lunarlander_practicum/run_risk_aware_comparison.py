"""Paired LunarLander comparison of Random, Probly and Risk-Aware Probly."""
import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, stdev
import sys
from time import perf_counter

from analyze_ensemble_timeouts import verify_time_limit
from run_baseline import digest, write_json
from run_controlled_ensemble import (
    BUDGET, INTERVAL, WIND, effect, evaluate, normalized_auc, table, verify_arms,
)
from train_ensemble_dqn import BASELINE, MEMBER_COUNT, RISK_AWARE, TRAINER_MODES, StepSchedule, make_estimator, run

LABELS = dict(zip(TRAINER_MODES, ("Random", "Probly", "Risk-Aware Probly")))
COLORS = ("#245d9c", "#b54a22", "#087864")
SCENARIOS = ("standard", "wind")
FIELDS = ("mean_return", "landing_rate", "crash_rate", "hovering_timeout_rate",
          "out_of_bounds_rate", "timeout_rate", "unknown_rate")
COMPARISONS = (("random", "disagreement"), ("random", "risk_aware"), ("disagreement", "risk_aware"))


def plan_for(smoke):
    steps, interval = (128, 64) if smoke else (BUDGET, INTERVAL)
    return {
        "phase": "smoke" if smoke else "paired_comparison",
        "training_steps": steps, "checkpoint_interval": interval,
        "checkpoint_steps": list(range(interval, steps + 1, interval)),
        "training_seeds": [20] if smoke else list(range(20, 30)),
        "validation_reset_seeds": [7098, 7099] if smoke else list(range(7000, 7024)),
        "test_reset_seeds": [8098, 8099] if smoke else list(range(8000, 8050)),
        "validate_wind": True, "wind": WIND, "modes": list(TRAINER_MODES),
        "hyperparameters": BASELINE, "ensemble_size": MEMBER_COUNT,
        "step_schedule": asdict(StepSchedule()), "risk_aware": asdict(RISK_AWARE),
        "evaluation_epsilon": 0, "evaluation_policy": "greedy mean Q, lowest-index ties",
        "primary_metric": "final held-out mean return without wind",
        "checkpoint_selection": "final scheduled checkpoint",
        "auc": f"trapezoidal validation return AUC divided by {steps - interval} steps",
        "threshold": 200, "confidence_interval": "95% paired t interval (df=9) over training seeds",
        "hover_timeout": "analyze_ensemble_timeouts.features on truncated nonterminal episodes",
    }


def verify_risk_log(directory):
    count = safer = 0
    with ((directory / "exploration.csv").open(newline="") as actions,
          (directory / "risk_exploration.csv").open(newline="") as diagnostics):
        explored = (r for r in csv.DictReader(actions) if r["exploration_branch"] == "True")
        for action, risk in zip(explored, csv.DictReader(diagnostics), strict=True):
            scores = [float(risk[f"score_{i}"]) for i in range(4)]
            risks = [float(risk[f"risk_{i}"]) for i in range(4)]
            selected = int(risk["selected_action"])
            if (action["environment_step"], action["selected_action"]) != (
                    risk["environment_step"], risk["selected_action"]) or selected != scores.index(max(scores)):
                raise ValueError(f"Inconsistent risk diagnostics: {directory}")
            safer += risks[selected] < risks[int(risk["highest_disagreement_action"])]
            count += 1
    return {"risk_scored_actions": count, "lower_proxy_risk_than_max_disagreement": safer}


def export(output, plan, metrics):
    table(output / "metrics.csv", metrics)
    index = {(r["mode"], r["panel"], r["training_steps"], r["training_seed"]): r for r in metrics}
    seeds = plan["training_seeds"]
    steps = plan["checkpoint_steps"]
    auc, aggregate, pairs = [], [], []

    def pair(metric, scenario, step, values):
        for baseline, candidate in COMPARISONS:
            for seed in seeds:
                pairs.append(dict(metric=metric, scenario=scenario, training_steps=step,
                                  baseline=baseline, candidate=candidate, training_seed=seed,
                                  delta=values[candidate, seed] - values[baseline, seed]))

    for scenario in SCENARIOS:
        auc_values = {}
        for mode in TRAINER_MODES:
            for seed in seeds:
                points = [(step, index[mode, f"validation_{scenario}", step, seed]["mean_return"])
                          for step in steps]
                value = normalized_auc(points)
                auc_values[mode, seed] = value
                auc.append(dict(scenario=scenario, mode=mode, training_seed=seed,
                                normalized_return_auc=value,
                                first_checkpoint_return_200=next((step for step, ret in points if ret >= 200), None),
                                budget=steps[-1]))
        pair("normalized_return_auc", scenario, steps[-1], auc_values)
        for split, checkpoints in (("validation", steps), ("test", steps[-1:])):
            panel = f"{split}_{scenario}"
            for step in checkpoints:
                for mode in TRAINER_MODES:
                    rows = [index[mode, panel, step, seed] for seed in seeds]
                    returns = [row["mean_return"] for row in rows]
                    aggregate.append(dict(mode=mode, panel=panel, training_steps=step,
                                          training_seed_count=len(rows), lowest_seed_mean=min(returns),
                                          return_sd_between_seeds=stdev(returns) if len(returns) > 1 else None,
                                          **{field: mean(row[field] for row in rows) for field in FIELDS}))
                for field in FIELDS:
                    pair(field, panel, step, {(mode, seed): index[mode, panel, step, seed][field]
                                            for mode in TRAINER_MODES for seed in seeds})
    groups = {}
    for row in pairs:
        key = tuple(row[k] for k in ("metric", "scenario", "training_steps", "baseline", "candidate"))
        groups.setdefault(key, []).append(row["delta"])
    effects = [dict(zip(("metric", "scenario", "training_steps", "baseline", "candidate"), key),
                    **effect(values)) for key, values in groups.items()]
    for filename, rows in (("learning_speed.csv", auc), ("aggregate.csv", aggregate),
                           ("paired_per_seed.csv", pairs), ("paired_effects.csv", effects)):
        table(output / filename, rows)
    plot(output, aggregate, auc, plan)


def plot(output, aggregate, auc, plan):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    end, end_axes = plt.subplots(4, 2, figsize=(10, 10), sharey="row", layout="constrained")
    for col, (scenario, title) in enumerate(zip(SCENARIOS, ("Ohne Wind", "Mit Wind"))):
        curve, area = axes[:, col]
        for i, (mode, color) in enumerate(zip(TRAINER_MODES, COLORS)):
            rows = [r for r in aggregate if r["mode"] == mode and r["panel"] == f"validation_{scenario}"]
            curve.plot([r["training_steps"] for r in rows], [r["mean_return"] for r in rows],
                       color=color, marker="o", label=LABELS[mode])
            values = [r["normalized_return_auc"] for r in auc if (r["mode"], r["scenario"]) == (mode, scenario)]
            area.bar(i, mean(values), color=color)
            area.scatter([i] * len(values), values, color="#242424", s=14)
            final = next(r for r in aggregate if r["mode"] == mode and r["panel"] == f"test_{scenario}")
            for ax, field in zip(end_axes[:, col], FIELDS[:4]):
                ax.bar(i, final[field] * (1 if field == "mean_return" else 100), color=color)
        curve.set(title=title, xlabel="Trainingsschritte (in Tausend)", ylabel="Return (Validierung)")
        curve.set_xticks(plan["checkpoint_steps"], [f"{step / 1000:g}" for step in plan["checkpoint_steps"]])
        curve.legend()
        area.set(ylabel="Normierte Return-AUC")
        end_axes[0, col].set_title(title)
        for ax, label in zip(end_axes[:, col], ("Return", "Landungen (%)", "Crashes (%)", "Hover-Timeouts (%)")):
            ax.set_ylabel(label)
        for ax in (area, *end_axes[:, col]):
            ax.set_xticks(range(len(LABELS)), list(LABELS.values()), fontsize=8)
        for ax in (curve, area, *end_axes[:, col]):
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
    fig.suptitle("Lernkurven und AUC")
    end.suptitle("Test am Endcheckpoint")
    for chart, filename in ((fig, "learning_and_auc.png"), (end, "test_outcomes.png")):
        with (output / filename).open("xb") as stream:
            chart.savefig(stream, format="png", dpi=160)
        plt.close(chart)


def compare(output, plan):
    if version("gymnasium") != "1.4.0":
        raise RuntimeError("Outcome instrumentation requires Gymnasium 1.4.0.")
    verify_time_limit()
    output.mkdir()
    started = perf_counter()
    source = output / "source"
    source.mkdir()
    names = ("run_risk_aware_comparison.py", "run_controlled_ensemble.py", "train_ensemble_dqn.py",
             "train_dqn.py", "analyze_ensemble_timeouts.py", "controlled_ensemble_probes.py",
             "run_ensemble_comparison.py", "observe_uncertainty.py", "run_baseline.py", "README.md")
    paths = [Path(__file__).with_name(name) for name in names]
    paths.append(Path(sys.modules[type(make_estimator([])).__module__].__file__))
    for path in paths:
        (source / path.name).write_bytes(path.read_bytes())
    plan = dict(plan, source_sha256={path.name: digest(source / path.name) for path in paths},
                command=sys.orig_argv, python=sys.version, platform=platform.platform(),
                packages={name: version(name) for name in ("gymnasium", "Box2D", "torch", "numpy", "probly", "matplotlib")})
    write_json(output / "config.json", plan)
    schedule = StepSchedule(**plan["step_schedule"])
    metrics, gates, timing = [], [], []
    for seed in plan["training_seeds"]:
        directories = {}
        for mode in TRAINER_MODES:
            parent = output / mode
            parent.mkdir(exist_ok=True)
            directory = parent / f"seed-{seed:04d}-attempt-01"
            run(directory, seed=seed, max_steps=plan["training_steps"], mode=mode,
                checkpoint_interval=plan["checkpoint_interval"], schedule=schedule)
            directories[mode] = directory
        metadata, gate = verify_arms(directories, seed, plan["training_steps"], plan["checkpoint_interval"], schedule)
        gates.append(dict(gate, **verify_risk_log(directories["risk_aware"])))
        for (mode, directory), run_info in zip(directories.items(), metadata, strict=True):
            panels, _ = evaluate(directory, mode, seed, run_info["checkpoints"], plan)
            metrics.extend(panels)
            timing.append(dict(mode=mode, training_seed=seed, training_seconds=run_info["wall_seconds"],
                               evaluation_seconds=sum(row["evaluation_seconds"] for row in panels)))
        print(f"Seed {seed}: alle drei Strategien verifiziert und ausgewertet", flush=True)
    table(output / "exploration_gate_and_actions.csv", gates)
    table(output / "timing.csv", timing)
    export(output, plan, metrics)
    write_json(output / "runtime.json", {"wall_seconds": perf_counter() - started, "status": "completed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--smoke", action="store_true")
    phase.add_argument("--dry-run", action="store_true")
    phase.add_argument("--full", action="store_true")
    args = parser.parse_args()
    plan = plan_for(args.smoke)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
    else:
        compare(args.output, plan)


if __name__ == "__main__":
    main()
