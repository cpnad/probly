"""Run or continue a paired E1/E2/E3 sweep in a dedicated output directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from compare_epsilon import STRATEGIES, compare
from run_baseline import BASELINE, EPSILON_MULTIPLIERS, digest, initialize, run, write_json
from summarize_baseline import load_runs

TRAINING_SEEDS = [42, 123, 456]
EVALUATION_SEEDS = list(range(1000, 1020))
REPORT_FILES = ("comparison.csv", "learning_curves.svg", "epsilon_curves.svg")


def experiment_config(root, strategy, smoke):
    overrides = {
        "training_seeds": TRAINING_SEEDS,
        "training_steps": 512 if smoke else 200_000,
        "checkpoint_interval": 128 if smoke else 50_000,
        "evaluation_seeds": EVALUATION_SEEDS[:2] if smoke else EVALUATION_SEEDS,
        "evaluation_split": "smoke" if smoke else "validation",
        "evaluate_wind_at_final": False,
    }
    config_path = root / "config.json"
    if not root.exists():
        initialize(root, device="cpu", smoke=smoke, shared_machine=False,
                   epsilon_strategy=strategy, comparison_overrides=overrides)
    config = json.loads(config_path.read_text())
    expected = {
        **BASELINE, **overrides, "epsilon_strategy": strategy, "device": "cpu",
        "epsilon_decay_per_episode": EPSILON_MULTIPLIERS[strategy],
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved settings differ from the requested sweep in {config_path}")
    for filename, checksum in config["source_sha256"].items():
        if digest(root / "source" / filename) != checksum:
            raise ValueError(f"Archived source differs in {root}: {filename}")
        if filename.endswith(".py") and digest(Path(__file__).with_name(filename)) != checksum:
            raise ValueError(f"Use the archived Python sources to continue {root}: {filename} changed")
    return config


def complete_attempt(root, config, seed):
    for directory in sorted(root.glob(f"seed-{seed:04d}-attempt-*")):
        metadata = directory / "run.json"
        if metadata.is_file() and json.loads(metadata.read_text())["status"] == "completed":
            load_runs(root, {**config, "training_seeds": [seed]})
            return True
    return False


def save_comparison(root, experiments):
    for index in range(1, 10000):
        output = root / f"comparison-{index:02d}"
        manifest = output / "report.json"
        if manifest.is_file():
            hashes = json.loads(manifest.read_text())
            if any(digest(output / name) != hashes[name] for name in REPORT_FILES):
                raise ValueError(f"Saved report failed verification: {output}")
            print(f"Verified existing comparison in {output}", flush=True)
            return
        if not output.exists():
            compare(experiments, output)
            write_json(manifest, {name: digest(output / name) for name in REPORT_FILES})
            print(f"Saved comparison in {output}", flush=True)
            return
    raise ValueError(f"No available comparison directory in {root}")


def sweep(root, smoke):
    mode = "smoke" if smoke else "full"
    marker = root / "sweep.json"
    if marker.is_file():
        if json.loads(marker.read_text())["mode"] != mode:
            raise ValueError(f"{root} already belongs to a different sweep mode")
    else:
        if any(root.iterdir()):
            raise ValueError(f"{root} is occupied and has no sweep metadata")
        with marker.open("x") as stream:
            json.dump({"mode": mode}, stream)
    experiments = {strategy: root / strategy for strategy in STRATEGIES}
    configs = {strategy: experiment_config(path, strategy, smoke)
               for strategy, path in experiments.items()}
    for seed in TRAINING_SEEDS:
        for strategy, experiment in experiments.items():
            config = configs[strategy]
            if complete_attempt(experiment, config, seed):
                print(f"{strategy} seed {seed}: verified and skipped", flush=True)
            else:
                print(f"{strategy} seed {seed}: starting a new attempt", flush=True)
                run(experiment, config, seed)
                load_runs(experiment, {**config, "training_seeds": [seed]})
    save_comparison(root, experiments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory or an existing sweep to continue")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="512 steps per run")
    mode.add_argument("--full", action="store_true", help="200,000 steps per run")
    args = parser.parse_args()
    try:
        args.output.mkdir(exist_ok=True)
        fd = os.open(args.output, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sweep(args.output, args.smoke)
        finally:
            os.close(fd)
    except BlockingIOError:
        parser.error(f"Another process holds the sweep lock for {args.output}")
    except (OSError, ValueError, AssertionError) as error:
        parser.error(f"Sweep stopped without replacing prior results: {error}")


if __name__ == "__main__":
    main()
