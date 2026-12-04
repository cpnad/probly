"""Step-matched paired Ensemble DQN experiment. Full execution is explicit."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from statistics import mean, median, stdev
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from analyze_ensemble_timeouts import features, rollout, verify_time_limit
from controlled_ensemble_probes import (
    ACTION_STEPS, ExperienceLog, HORIZON, PROBE_SOURCE, build_probes, probe_responses, score_probes,
)
from observe_uncertainty import FrozenDQN, write_csv
from run_baseline import digest, write_json
from run_ensemble_comparison import checkpoint_paths
from train_ensemble_dqn import BASELINE, MEMBER_COUNT, MODES, RISK_AWARE, StepSchedule, make_estimator, run

TRAINING_SEEDS = tuple(range(10, 20))
VALIDATION = tuple(range(5000, 5024))
FINAL_TEST = tuple(range(6000, 6050))
WIND = {"wind_power": 15., "turbulence_power": 1.5}
OUTCOMES = ("landing", "crash", "out_of_bounds", "timeout", "unknown")
T95_DF9 = 2.262157
BUDGET = 200_000
INTERVAL = 50_000
CONTINUATION = ("Results/20261201-ensemble-comparison-validation-01/"
                "random/seed-0002-attempt-01")


def table(path, rows):
    write_csv(path, list(rows[0]), (row.values() for row in rows))


def verify_pair(control, guided, seed, steps, interval, schedule):
    return verify_arms(dict(zip(MODES, (control, guided), strict=True)), seed, steps, interval, schedule)


def verify_arms(directories, seed, steps, interval, schedule):
    finals = []
    configs = []
    for mode, directory in directories.items():
        cfg = json.loads((directory/"config.json").read_text())
        if cfg.pop("exploration_mode") != mode or cfg["training_seed"] != seed:
            raise ValueError(f"Unexpected mode or seed: {directory}")
        if mode == "risk_aware":
            if cfg.pop("risk_aware") != asdict(RISK_AWARE):
                raise ValueError(f"Unexpected risk settings: {directory}")
        configs.append(cfg)
        metadata = json.loads((directory/"run.json").read_text())
        updates = max(0, steps-BASELINE["batch_size"]+1)
        if (metadata["status"],metadata["training_steps"],metadata["member_updates"]) != (
                "completed",steps,[updates]*MEMBER_COUNT):
            raise ValueError(f"Wrong training budget or update count: {directory}")
        if metadata["target_sync_steps"] != list(range(schedule.target_sync_steps,steps+1,schedule.target_sync_steps)):
            raise ValueError(f"Wrong actual target-copy schedule: {directory}")
        expected = set(range(interval,steps+1,interval)) | {steps}
        if {c["step"] for c in metadata["checkpoints"]} != expected:
            raise ValueError(f"Wrong checkpoint schedule: {directory}")
        for step in sorted(expected):
            entries = [c for c in metadata["checkpoints"] if c["step"]==step]
            checkpoint_paths(directory, step, entries)
            if any(c["optimizer_updates"] != max(0, step-BASELINE["batch_size"]+1) for c in entries):
                raise ValueError(f"Wrong checkpoint update count: {directory}, step {step}")
        finals.append(metadata)
    if any(cfg != configs[0] for cfg in configs[1:]):
        raise ValueError("Training settings differ within a seed pair.")

    branch_rng = random.Random(seed)
    action_counts = {mode: [0]*4 for mode in directories}
    exploration_counts = 0
    with ExitStack() as stack:
        readers = [csv.DictReader(stack.enter_context((directory/"exploration.csv").open(newline="")))
                   for directory in directories.values()]
        count = 0
        for count, pair in enumerate(zip(*readers, strict=True), 1):
            epsilon = schedule.epsilon(count-1)
            explored = branch_rng.random() < epsilon
            for mode, row in zip(directories, pair, strict=True):
                if (int(row["environment_step"]),float(row["epsilon"]),row["exploration_branch"]) != (
                        count,epsilon,str(explored)):
                    raise ValueError(f"Action gate mismatch at step {count}")
                if not explored and row["differs_from_greedy_mean_q"] != "False":
                    raise ValueError(f"Non-greedy action outside exploration at step {count}")
                if explored:
                    action_counts[mode][int(row["selected_action"])] += 1
            exploration_counts += explored
        if count != steps:
            raise ValueError("Wrong number of logged decisions.")
    return finals, {"training_seed": seed, "exploration_steps_per_arm": exploration_counts,
                    **{f"{mode}_explore_action_{i}": n
                       for mode, counts in action_counts.items() for i,n in enumerate(counts)}}


class DiscardSteps:
    def writerow(self, row):
        pass


def evaluate(directory, mode, seed, entries, plan, probes=None, responses=None):
    panels, probe_rows, episodes = [], [], []
    for step in plan["checkpoint_steps"]:
        models = checkpoint_paths(directory,step,[c for c in entries if c["step"]==step])
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            estimator = make_estimator([FrozenDQN(path) for path in models])
            if probes is not None:
                for row in score_probes(estimator, probes, responses):
                    probe_rows.append({"training_seed":seed,"mode":mode,"training_steps":step,**row})
            scenarios = [("validation_standard", plan["validation_reset_seeds"], False)]
            if plan.get("validate_wind"):
                scenarios.append(("validation_wind", plan["validation_reset_seeds"], True))
            if step == plan["training_steps"]:
                scenarios.extend([("test_standard",plan["test_reset_seeds"],False),
                                  ("test_wind",plan["test_reset_seeds"],True)])
            for panel, reset_seeds, wind in scenarios:
                started = perf_counter()
                env = gym.make(BASELINE["environment"], enable_wind=wind, max_episode_steps=1000, **WIND)
                panel_rows = []
                try:
                    for reset in reset_seeds:
                        episode, states, _ = rollout(env,estimator,reset,(mode,seed,reset),DiscardSteps())
                        timeout_type = features(states)["timeout_type"] if episode["outcome"]=="timeout" else ""
                        row = {"panel":panel,"training_steps":step,**episode,"timeout_type":timeout_type}
                        panel_rows.append(row)
                        episodes.append(row)
                finally:
                    env.close()
                counts = Counter(r["outcome"] for r in panel_rows)
                n = len(panel_rows)
                returns = [row["return"] for row in panel_rows]
                hover = sum(row["timeout_type"]=="hovering" for row in panel_rows)
                panels.append({"mode":mode,"training_seed":seed,"panel":panel,"training_steps":step,
                               "episode_count":n,"mean_return":mean(returns),"median_return":median(returns),
                               "episode_return_sample_sd":stdev(returns),
                               "mean_length":mean(r["length"] for r in panel_rows),
                               **{f"{name}_rate":counts[name]/n for name in OUTCOMES},
                               "hovering_timeout_rate":hover/n,"other_timeout_rate":(counts["timeout"]-hover)/n,
                               "evaluation_seconds":perf_counter()-started})
    table(directory/"evaluation.csv",episodes)
    if probes is not None:
        table(directory/"probe_q.csv",probe_rows)
    return panels, probe_rows


def normalized_auc(points):
    ordered = sorted(points)
    width = ordered[-1][0]-ordered[0][0]
    return sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(ordered,ordered[1:]))/width


def effect(values):
    average = mean(values)
    sd = stdev(values) if len(values)>1 else None
    margin = T95_DF9*sd/np.sqrt(10) if len(values)==10 else None
    return {"paired_seed_count":len(values),"mean_delta":average,"paired_sample_sd":sd,
            "cohen_dz":average/sd if sd else None,
            "paired_t95_lower":average-margin if margin is not None else None,
            "paired_t95_upper":average+margin if margin is not None else None,
            "positive_pairs":sum(value>0 for value in values)}


def export(output, plan, metrics, experience, probes):
    table(output/"metrics.csv",metrics)
    table(output/"experience_windows.csv",experience)
    table(output/"probe_q.csv",probes)
    seeds = plan["training_seeds"]
    auc = []
    paired_groups = {}
    for seed in seeds:
        for mode in MODES:
            rows = [r for r in metrics if r["training_seed"]==seed and r["mode"]==mode
                    and r["panel"]=="validation_standard"]
            points = [(r["training_steps"],r["mean_return"]) for r in rows]
            auc.append({"training_seed":seed,"mode":mode,"normalized_return_auc":normalized_auc(points),
                        "first_checkpoint_return_200":next((step for step,value in points if value>=200),None),
                        "last_checkpoint_if_censored":plan["training_steps"]})
    table(output/"learning_speed.csv",auc)
    indexed = {(r["mode"],r["training_seed"]):r["normalized_return_auc"] for r in auc}
    paired_groups["validation_AUC/normalized_return_auc"] = {
        seed:indexed[MODES[1],seed]-indexed[MODES[0],seed] for seed in seeds}

    for panel, step in sorted({(r["panel"],r["training_steps"]) for r in metrics}):
        rows = {(r["mode"],r["training_seed"]):r for r in metrics
                if r["panel"]==panel and r["training_steps"]==step}
        for field in ("mean_return","median_return","landing_rate","crash_rate","out_of_bounds_rate",
                      "timeout_rate","hovering_timeout_rate","other_timeout_rate"):
            paired_groups[f"{panel}/{step}/{field}"] = {
                seed:rows[MODES[1],seed][field]-rows[MODES[0],seed][field] for seed in seeds}
    for step in plan["checkpoint_steps"]:
        rows = {(r["mode"],r["training_seed"]):r for r in experience if r["training_steps"]==step}
        for field in (f"{name}_fraction" for name in ExperienceLog.names):
            paired_groups[f"experience/{step}/{field}"] = {
                seed:rows[MODES[1],seed][field]-rows[MODES[0],seed][field] for seed in seeds}
        for response in ("sustained_flight","near_pad_descent","landed"):
            fractions = {}
            for mode in MODES:
                for seed in seeds:
                    chosen=[r for r in probes if (r["mode"],r["training_seed"],r["training_steps"],r["rank"])
                            ==(mode,seed,step,1)]
                    fractions[mode,seed]=mean(r["response"]==response for r in chosen)
            paired_groups[f"probe/{step}/greedy_{response}_fraction"] = {
                seed:fractions[MODES[1],seed]-fractions[MODES[0],seed] for seed in seeds}
        for field in ("mean_q_std", "braking_minus_descending_margin", "max_spread_braking_fraction"):
            values = {}
            for mode in MODES:
                for seed in seeds:
                    panel = [r for r in probes if (r["mode"], r["training_seed"], r["training_steps"])
                             == (mode, seed, step)]
                    if field == "mean_q_std":
                        values[mode, seed] = mean(r["q_std"] for r in panel)
                    elif field == "max_spread_braking_fraction":
                        values[mode, seed] = mean(
                            max((r for r in panel if r["probe_id"] == probe_id),
                                key=lambda r: (r["q_std"], -r["action"]))["initial_motion"] == "braking_or_level"
                            for probe_id in {r["probe_id"] for r in panel})
                    else:
                        margins = []
                        for probe_id in {r["probe_id"] for r in panel}:
                            flight = [r["q_mean"] for r in panel if r["probe_id"] == probe_id
                                      and r["initial_motion"] == "braking_or_level"]
                            descent = [r["q_mean"] for r in panel if r["probe_id"] == probe_id
                                       and r["initial_motion"] == "descending"]
                            if flight and descent:
                                margins.append(max(flight) - max(descent))
                        if margins:
                            values[mode, seed] = mean(margins)
            if values:
                paired_groups[f"probe/{step}/{field}"] = {
                    seed: values[MODES[1], seed]-values[MODES[0], seed] for seed in seeds}
    for field in ("mean_return","landing_rate"):
        step=plan["training_steps"]
        standard=paired_groups[f"test_standard/{step}/{field}"]
        wind=paired_groups[f"test_wind/{step}/{field}"]
        paired_groups[f"test_wind_minus_standard/{step}/{field}"]={
            seed:wind[seed]-standard[seed] for seed in seeds}
    table(output/"paired_per_seed.csv",[{"metric":key,"training_seed":seed,"guided_minus_random":value}
                                      for key, group in paired_groups.items() for seed,value in group.items()])
    effects=[{"metric":key,**effect(list(group.values()))} for key,group in paired_groups.items()]
    table(output/"paired_effects.csv",effects)
    aggregate=[]
    summary_fields=("mean_return","median_return","mean_length","landing_rate","crash_rate",
                    "out_of_bounds_rate","timeout_rate","hovering_timeout_rate","other_timeout_rate")
    for mode,panel,step in sorted({(r["mode"],r["panel"],r["training_steps"]) for r in metrics}):
        rows=[r for r in metrics if (r["mode"],r["panel"],r["training_steps"])==(mode,panel,step)]
        aggregate.append({"mode":mode,"panel":panel,"training_steps":step,"training_seed_count":len(rows),
                          **{k:mean(r[k] for r in rows) for k in summary_fields}})
    table(output/"aggregate.csv",aggregate)
    plot(output, aggregate, paired_groups, plan)


def plot(output, aggregate, paired_groups, plan):
    from matplotlib import pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for mode in MODES:
        rows=[r for r in aggregate if r["mode"]==mode and r["panel"]=="validation_standard"]
        axes[0].plot([r["training_steps"] for r in rows],[r["mean_return"] for r in rows],
                     marker="o",label=mode)
    axes[0].set(xlabel="Umgebungsschritte",ylabel="Mittlerer Validierungsreturn",title="Lernkurven")
    axes[0].legend()
    auc=paired_groups["validation_AUC/normalized_return_auc"]
    axes[1].axhline(0,color="grey",linewidth=1)
    axes[1].scatter(list(auc),list(auc.values()),label="Seed-Paare")
    axes[1].axhline(mean(auc.values()),color="#b04b2b",linestyle="--",label="Mittelwert")
    axes[1].set(xlabel="Trainingsseed",ylabel="Guided − random (normierte AUC)",title="Gepaarter Primäreffekt")
    axes[1].legend()
    fig.suptitle(plan["phase"])
    fig.savefig(output/"learning_and_paired_auc.png",dpi=160)
    plt.close(fig)


def make_plan(smoke):
    steps, interval = (5000,2500) if smoke else (BUDGET,INTERVAL)
    return {"phase":"smoke" if smoke else "validation_and_held_out", "training_steps":steps,
            "checkpoint_interval":interval, "checkpoint_steps":list(range(interval,steps+1,interval)),
            "training_seeds":[TRAINING_SEEDS[0]] if smoke else list(TRAINING_SEEDS),
            "validation_reset_seeds":[5098,5099] if smoke else list(VALIDATION),
            "test_reset_seeds":[6098,6099] if smoke else list(FINAL_TEST),
            "modes":list(MODES),"ensemble_size":MEMBER_COUNT,"evaluation_epsilon":0,"evaluation_policy":"greedy mean Q",
            "step_schedule":asdict(StepSchedule()),"epsilon_formula":"max(.05, .995 ** (elapsed_steps / 500))",
            "wind":WIND,"hyperparameters":BASELINE,
            "primary_metric":f"trapezoidal return AUC divided by interval width, {interval}–{steps} steps",
            "threshold":200,"paired_difference":"disagreement minus random",
            "confidence_interval":"95% paired t interval (df=9) over independent training seeds",
            "timeout_classifier":"Reuse frozen Step 2 rules in analyze_ensemble_timeouts.features",
            "probe_action_response":(
                f"Hold candidate action for {ACTION_STEPS} steps, then use the fixed historical "
                f"random-exploration ensemble (seed 2, greedy) for up to {HORIZON} total steps. "
                "Short-rollout labels depend on this continuation and are diagnostic."
            ),
            "probe_initial_motion":"After four steps: altitude loss <= .004 is braking-or-level; loss >= .008 is descending.",
            "experience_rules":{
                "recovery":"max(abs(vx),abs(vy),abs(angle)) >= .40 and decreases by >= .025",
                "stabilization_entry":"same index crosses from >= .15 to < .15",
                "low_altitude_hover_like":"no contacts, |x|<=.24, y in [.025,.18], |vx|<=.15, |vy|<=.10, |angle|<=.20",
                "near_pad_descent":"no contacts, |x|<=.24, y in [.05,.30], vy in [-.45,-.15], |vx|<=.25, |angle|<=.25",
            }}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    phase=parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--smoke",action="store_true")
    phase.add_argument("--full",action="store_true")
    phase.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    plan=make_plan(args.smoke)
    if args.dry_run:
        print(json.dumps(plan,indent=2))
        return
    verify_time_limit()
    if version("gymnasium")!="1.4.0":
        parser.error("Outcome instrumentation requires Gymnasium 1.4.0.")
    args.output.mkdir()
    started=perf_counter()
    torch.set_num_threads(1)
    names=("run_controlled_ensemble.py","controlled_ensemble_probes.py","train_ensemble_dqn.py",
           "train_dqn.py","analyze_ensemble_timeouts.py","run_ensemble_comparison.py",
           "observe_uncertainty.py","run_baseline.py","evaluate_probly_lcb.py",
           "compare_epsilon.py","summarize_baseline.py","README.md")
    sources=[Path(__file__).with_name(name) for name in names]
    sources.append(Path(sys.modules[type(make_estimator([])).__module__].__file__))
    archive=args.output/"source"
    archive.mkdir()
    for path in sources:
        (archive/path.name).write_bytes(path.read_bytes())
    probe_path=Path(__file__).resolve().parent/PROBE_SOURCE
    probes=build_probes(probe_path)
    reference=Path(__file__).resolve().parent/CONTINUATION
    metadata=json.loads((reference/"run.json").read_text())
    entries=[c for c in metadata["checkpoints"] if c["step"]==BUDGET]
    reference_paths=checkpoint_paths(reference,BUDGET,entries)
    with torch.random.fork_rng(devices=[]):
        responses=probe_responses(probes,make_estimator([FrozenDQN(p) for p in reference_paths]))
    write_json(args.output/"fixed_probes.json",probes)
    table(args.output/"probe_action_responses.csv",responses)
    plan.update(source_sha256={path.name:digest(path) for path in sources},
                probe_archive_sha256=digest(probe_path),fixed_probes_sha256=digest(args.output/"fixed_probes.json"),
                probe_action_responses_sha256=digest(args.output/"probe_action_responses.csv"),
                probe_continuation_checkpoints={str(path):digest(path) for path in reference_paths},
                command=sys.orig_argv, python=sys.version,platform=platform.platform(),
                packages={name:version(name) for name in ("gymnasium","Box2D","torch","numpy","probly","matplotlib")})
    write_json(args.output/"config.json",plan)
    gates, metrics, experiences, q_rows, timings=[],[],[],[],[]
    schedule=StepSchedule()
    for seed in plan["training_seeds"]:
        directories=[]
        for mode in MODES:
            parent=args.output/mode
            parent.mkdir(exist_ok=True)
            directory=parent/f"seed-{seed:04d}-attempt-01"
            experience=ExperienceLog(plan["checkpoint_steps"])
            run(directory,seed=seed,max_steps=plan["training_steps"],mode=mode,
                checkpoint_interval=plan["checkpoint_interval"],schedule=schedule,on_transition=experience)
            table(directory/"experience_windows.csv",experience.windows)
            experiences.extend({"mode":mode,"training_seed":seed,**row} for row in experience.windows)
            directories.append(directory)
        metadata, gate=verify_pair(*directories,seed,plan["training_steps"],plan["checkpoint_interval"],schedule)
        gates.append(gate)
        for directory,mode,meta in zip(directories,MODES,metadata,strict=True):
            rows, probes_out=evaluate(directory,mode,seed,meta["checkpoints"],plan,probes,responses)
            metrics.extend(rows)
            q_rows.extend(probes_out)
            timings.append({"mode":mode,"training_seed":seed,"training_seconds":meta["wall_seconds"],
                            "evaluation_seconds":sum(r["evaluation_seconds"] for r in rows)})
        print(f"Verified and evaluated paired seed {seed}",flush=True)
    table(args.output/"exploration_gate_and_actions.csv",gates)
    table(args.output/"timing.csv",timings)
    export(args.output,plan,metrics,experiences,q_rows)
    write_json(args.output/"runtime.json",{"wall_seconds":perf_counter()-started})


if __name__=="__main__":
    main()
