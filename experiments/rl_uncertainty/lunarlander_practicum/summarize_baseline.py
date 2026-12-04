"""Verify a completed baseline experiment and regenerate its report."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev


def load_runs(root, config):
    results = defaultdict(list)
    details = {}
    final_step = config["training_steps"]
    expected_steps = set(range(config["checkpoint_interval"], final_step + 1,
                               config["checkpoint_interval"])) | {final_step}
    for seed in config["training_seeds"]:
        for run_dir in sorted(root.glob(f"seed-{seed:04d}-attempt-*")):
            metadata = run_dir / "run.json"
            if not metadata.is_file():
                continue
            run = json.loads(metadata.read_text())
            if run["status"] == "completed":
                break
        else:
            raise ValueError(f"No completed run for seed {seed}")
        details[seed] = (run_dir.name, run)
        assert run["training_seed"] == seed
        if "config_sha256" in run:
            assert hashlib.sha256((root / "config.json").read_bytes()).hexdigest() == run["config_sha256"]
            assert run["final_model"] == f"checkpoints/step-{final_step:09d}.pth"
        assert {item["step"] for item in run["checkpoints"]} == expected_steps
        for item in run["checkpoints"]:
            path = run_dir / "checkpoints" / item["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        with (run_dir / "training.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
            assert int(rows[-1]["training_steps"]) == final_step
            assert sum(int(row["length"]) for row in rows) == final_step
            assert int(rows[-1]["optimizer_updates"]) == max(0, final_step - config["replay_warmup"] + 1)
        with (run_dir / "evaluation.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                results[seed, int(row["training_steps"]), row["scenario"]].append(row)
        keys = {(seed, step, "standard") for step in expected_steps}
        if config.get("evaluate_wind_at_final", True):
            keys.add((seed, final_step, "wind"))
        assert {key for key in results if key[0] == seed} == keys
        for key in keys:
            assert [int(row["reset_seed"]) for row in results[key]] == config["evaluation_seeds"]
    return results, details


def metrics(results, details):
    output = []
    for (seed, step, scenario), episodes in sorted(results.items()):
        values = [float(row["return"]) for row in episodes]
        outcomes = Counter(row["outcome"] for row in episodes)
        count = len(episodes)
        row = {
            "training_seed": seed, "training_steps": step, "scenario": scenario,
            "training_seed_count": 1, "evaluation_episodes_per_seed": count,
            "mean_return": mean(values), "episode_return_sd": stdev(values) if count > 1 else "",
            "between_seed_sd": "",
            "training_seconds": details[seed][1]["training_seconds"] if step ==
            details[seed][1]["checkpoints"][-1]["step"] else "",
        }
        for outcome in ("landing", "crash", "out_of_bounds", "timeout", "unknown"):
            row[outcome + "_count"] = outcomes[outcome]
            row[outcome + "_rate"] = outcomes[outcome] / count
        output.append(row)
    aggregate = []
    for step, scenario in sorted({(row["training_steps"], row["scenario"]) for row in output}):
        rows = [row for row in output if (row["training_steps"], row["scenario"]) == (step, scenario)]
        summary = dict(rows[0], training_seed="all", training_seed_count=len(rows))
        for field in summary:
            if field.endswith("_count") and field != "training_seed_count":
                summary[field] = sum(row[field] for row in rows)
            if field.endswith("_rate") or field in ("mean_return", "episode_return_sd", "training_seconds"):
                values = [row[field] for row in rows if row[field] != ""]
                summary[field] = mean(values) if values else ""
        summary["between_seed_sd"] = stdev(row["mean_return"] for row in rows) if len(rows) > 1 else ""
        aggregate.append(summary)
    return output, aggregate


def plot(root, rows, aggregate, *, split="held-out"):
    standard = [row for row in rows if row["scenario"] == "standard"]
    averages = [row for row in aggregate if row["scenario"] == "standard"]
    steps = max(row["training_steps"] for row in standard)
    low = min(0, *(row["mean_return"] for row in standard)) - 15
    high = max(200, *(row["mean_return"] for row in standard)) + 15

    first_tick = averages[0]["training_steps"] if split == "smoke" and len(averages) > 1 else 0

    def x(step):
        return 74 + 680 * (step - first_tick) / (steps - first_tick)

    def y(value):
        return 393 - 323 * (value - low) / (high - low)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="470" viewBox="0 0 820 470">',
           '<rect width="820" height="470" fill="white"/>',
           '<g font-family="sans-serif" fill="#202735">',
           '<text x="74" y="30" font-size="22" font-weight="bold">Standard DQN learning curve</text>',
           f'<text x="74" y="52" font-size="13">Greedy {split} evaluation · individual seeds in gray · mean in blue</text>']
    for value in range(-300, 401, 50):
        if low <= value <= high:
            py = y(value)
            svg.extend([f'<path d="M74 {py:.1f}H754" stroke="#e3e8ed"/>',
                        f'<text x="63" y="{py+4:.1f}" text-anchor="end" font-size="12">{value}</text>'])
    for row in averages:
        step = row["training_steps"]
        px = x(step)
        label = str(step) if step < 1000 else f"{step/1000:g}k"
        svg.append(f'<text x="{px:.1f}" y="415" text-anchor="middle" font-size="12">{label}</text>')
    svg.extend(['<path d="M74 70V393H754" fill="none" stroke="#333"/>',
                '<text x="414" y="444" text-anchor="middle" font-size="14">Training environment steps</text>',
                '<text transform="translate(20 230) rotate(-90)" text-anchor="middle" font-size="14">Episode return</text>'])
    series = [[row for row in standard if row["training_seed"] == seed]
              for seed in sorted({row["training_seed"] for row in standard})]
    for points, color, width in [(group, "#a0aab7", 1.5) for group in series] + [(averages, "#145cc5", 3)]:
        coords = " ".join(f'{x(row["training_steps"]):.1f},{y(row["mean_return"]):.1f}' for row in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}"/>')
        if len(points) == 1:
            row = points[0]
            svg.append(f'<circle cx="{x(row["training_steps"]):.1f}" cy="{y(row["mean_return"]):.1f}" r="3" fill="{color}"/>')
    svg.append("</g></svg>")
    (root / "plots").mkdir(exist_ok=True)
    (root / "plots" / "learning_curve.svg").write_text("\n".join(svg) + "\n")


def report(root, config, rows, aggregate, details):
    final_step = config["training_steps"]
    standard, wind = [row for row in aggregate if row["training_steps"] == final_step]
    lines = [
        "# Standard DQN baseline", "",
        f"Each of {len(details)} independent training seeds ran for {final_step:,} environment steps. "
        f"Each checkpoint was evaluated greedily on {len(config['evaluation_seeds'])} "
        f"{config['evaluation_split']} reset seeds. "
        "Wind evaluation used the final checkpoint.", "",
        "| Training seed | Standard return | Episode SD | Landing | Crash | Wind return | Wind change | Training seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    reached = {}
    for seed in details:
        base, windy = [row for row in rows if row["training_seed"] == seed and row["training_steps"] == final_step]
        delta = windy["mean_return"] - base["mean_return"]
        lines.append(f"| {seed} | {base['mean_return']:.2f} | {base['episode_return_sd']:.2f} | "
                     f"{base['landing_rate']:.1%} | {base['crash_rate']:.1%} | "
                     f"{windy['mean_return']:.2f} | {delta:+.2f} | {base['training_seconds']:.1f} |")
        for row in rows:
            if (row["training_seed"] == seed and row["scenario"] == "standard" and
                    row["mean_return"] >= config["sample_efficiency_threshold"]):
                reached[seed] = row["training_steps"]
                break
    lines += [
        "", f"Standard return was **{standard['mean_return']:.2f}** "
        f"(between-seed sample SD **{standard['between_seed_sd']:.2f}**). The lowest seed mean was "
        f"{min(row['mean_return'] for row in rows if row['training_steps'] == final_step and row['scenario'] == 'standard'):.2f}.",
        "", f"Wind return was **{wind['mean_return']:.2f}** "
        f"(between-seed sample SD **{wind['between_seed_sd']:.2f}**, paired mean change "
        f"**{wind['mean_return'] - standard['mean_return']:+.2f}**).",
        "", "| Scenario | Landing | Crash | Out of bounds | Timeout | Unknown |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in (standard, wind):
        lines.append("| " + row["scenario"] + " | " + " | ".join(
            f"{row[outcome + '_rate']:.1%}" for outcome in
            ("landing", "crash", "out_of_bounds", "timeout", "unknown")) + " |")
    observations = ", ".join(f"seed {seed} at {step:,}" for seed, step in reached.items()) or "none"
    lines += [
        "", f"First scheduled checkpoint reaching mean return {config['sample_efficiency_threshold']} "
        f"({len(reached)}/{len(details)} seeds) had these observations: {observations}. "
        f"Other seeds were censored at {final_step:,} steps.",
        "", "Training durations were measured on concurrently running x86_64 CPU processes. "
        "Use comparable machine load and thread settings for timing comparisons.",
        "", "See `config.json` for the resolved hyperparameters, `metrics.csv` for complete metrics, "
        "and `plots/learning_curve.svg` for the learning curve.", "",
        "## Reproduce", "",
        "Run from the project root using the recorded Python and package versions. "
        "On this Mac, use the x86_64 interpreter for the existing virtual environment. "
        "Use a fresh experiment directory. The archived sources and hashes identify the training code.", "",
        "```sh",
        "experiment=Results/standard-dqn-reproduction-01",
        'arch -x86_64 .venv/bin/python -B run_baseline.py "$experiment" --init'
        + (f" --epsilon-strategy {config['epsilon_strategy']}" if "epsilon_strategy" in config else ""),
        f"for seed in {' '.join(map(str, config['training_seeds']))}; do",
        "  arch -x86_64 .venv/bin/python -B run_baseline.py \"$experiment\" --seed \"$seed\" || break",
        "done",
        "python3 -B summarize_baseline.py \"$experiment\"",
        "```", "",
        "The command loop above runs serially. Record that difference when comparing training duration.", "",
    ]
    (root / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, help="Write the report to a new directory")
    args = parser.parse_args()
    root = args.experiment
    config = json.loads((root / "config.json").read_text())
    results, details = load_runs(root, config)
    rows, aggregate = metrics(results, details)
    output = args.output or root
    if args.output is not None:
        output.mkdir()
    elif any((output / name).exists()
             for name in ("metrics.csv", "summary.md", "plots/learning_curve.svg")):
        parser.error("Report artifacts already exist. Use --output with a new directory.")
    with (output / "metrics.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows + aggregate)
    plot(output, rows, aggregate, split=config["evaluation_split"])
    if config["evaluation_split"] == "smoke":
        with (output / "summary.md").open("x") as file:
            file.write(f"# Standard DQN smoke check\n\nVerified {len(details)} training seed "
                       f"at {config['training_steps']} steps with "
                       f"{len(config['evaluation_seeds'])} evaluation reset seed. "
                       "The evaluation checks the artifact pipeline.\n")
    else:
        report(output, config, rows, aggregate, details)


if __name__ == "__main__":
    main()
