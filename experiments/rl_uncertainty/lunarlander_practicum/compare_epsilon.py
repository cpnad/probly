"""Compare completed E1, E2 and E3 experiments at matched training budgets."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from summarize_baseline import load_runs, metrics

STRATEGIES = ("E1", "E2", "E3")
COLORS = ("#2459a9", "#08784d", "#b34424")


def plot(path, curves, *, title, x_label, y_label):
    xs = sorted({x for points in curves.values() for x, _ in points})
    values = [y for points in curves.values() for _, y in points]
    low, high = min(values), max(values)
    pad = (high - low) * 0.1 or 0.01
    low, high = low - pad, high + pad

    def x_pos(x):
        return 86 + 552 * (x - xs[0]) / max(1, xs[-1] - xs[0])

    def y_pos(y):
        return 300 - 230 * (y - low) / (high - low)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 395">',
           '<rect width="700" height="395" fill="white"/>',
           '<g font-family="sans-serif" fill="#202735">',
           f'<text x="86" y="32" font-size="21" font-weight="bold">{title}</text>',
           '<path d="M86 70V300H638" fill="none" stroke="#202735"/>',
           f'<text x="362" y="350" text-anchor="middle">{x_label}</text>',
           f'<text transform="translate(20 185) rotate(-90)" text-anchor="middle">{y_label}</text>']
    for index in range(5):
        value = low + (high - low) * index / 4
        y = y_pos(value)
        svg.append(f'<path d="M86 {y:.2f}H638" stroke="#e0e5eb"/>')
        svg.append(f'<text x="78" y="{y+4:.2f}" text-anchor="end" font-size="12">{value:.4g}</text>')
    for index in sorted({round(i * (len(xs) - 1) / 4) for i in range(5)}):
        x = xs[index]
        svg.append(f'<text x="{x_pos(x):.2f}" y="322" text-anchor="middle" font-size="12">{x}</text>')
    for index, (strategy, color) in enumerate(zip(STRATEGIES, COLORS)):
        points = [(x_pos(x), y_pos(y)) for x, y in curves[strategy]]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in points:
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"/>')
        svg.append(f'<text x="{280+72*index}" y="378" fill="{color}">{strategy}</text>')
    svg.append("</g></svg>")
    with path.open("x") as file:
        file.write("\n".join(svg) + "\n")


def compare(roots, output):
    common = None
    table = []
    reward_curves = {}
    epsilon_curves = {}
    control = {}
    for strategy in STRATEGIES:
        root = roots[strategy]
        config = json.loads((root / "config.json").read_text())
        if config["epsilon_strategy"] != strategy:
            raise ValueError(f"{root} does not contain {strategy}")
        settings = {key: value for key, value in config.items()
                    if key not in {"epsilon_strategy", "epsilon_decay_per_episode"}}
        if common is None:
            common = settings
        elif settings != common:
            raise ValueError("Experiments must use the same settings apart from epsilon decay.")
        results, details = load_runs(root, config)
        per_seed, aggregate = metrics(results, details)
        reward_curves[strategy] = [(row["training_steps"], row["mean_return"])
                                   for row in aggregate if row["scenario"] == "standard"]
        sequences = []
        for run_id, _ in details.values():
            with (root / run_id / "training.csv").open(newline="") as file:
                logged = list(csv.DictReader(file))
            sequences.append([float(row["epsilon"]) for row in logged])
        epsilon_curves[strategy] = [(episode, mean(values))
                                    for episode, values in enumerate(zip(*sequences), 1)]
        for row in per_seed + aggregate:
            key = (row["training_seed"], row["training_steps"], row["scenario"])
            if strategy == "E1":
                control[key] = row["mean_return"]
            table.append({
                "strategy": strategy, "multiplier": config["epsilon_decay_per_episode"],
                "evaluation_split": config["evaluation_split"], **row,
                "return_delta_vs_e1": row["mean_return"] - control[key],
            })

    output.mkdir()
    with (output / "comparison.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plot(output / "learning_curves.svg", reward_curves,
         title=f"Greedy evaluation ({common['evaluation_split']})",
         x_label="Training environment steps", y_label="Mean episode return")
    last_shared_episode = min(len(points) for points in epsilon_curves.values())
    plot(output / "epsilon_curves.svg",
         {strategy: points[:last_shared_episode] for strategy, points in epsilon_curves.items()},
         title="Logged epsilon at common episodes",
         x_label="Training episode", y_label="Random-action probability")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for strategy in STRATEGIES:
        parser.add_argument(strategy.lower(), type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    compare({strategy: getattr(args, strategy.lower()) for strategy in STRATEGIES}, args.output)


if __name__ == "__main__":
    main()
