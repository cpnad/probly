"""Observe a completed E1/E2/E3 sweep with Probly in a separate CPU process."""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import gymnasium as gym
import numpy as np
import torch

from compare_epsilon import STRATEGIES
from run_baseline import EPSILON_MULTIPLIERS, digest, write_json
from summarize_baseline import load_runs
from train_dqn import BASELINE, DQN

PROBE_SEEDS = tuple(range(3000, 3004))
PROBE_ACTION_SEED = 314159
STATES_PER_SEED = 8


class FrozenDQN:
    """Adapt a checkpoint to Probly's batch_q_values interface."""

    def __init__(self, checkpoint):
        self.model = DQN().eval().requires_grad_(False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def batch_q_values(self, states):
        return self.model(torch.as_tensor(states, dtype=torch.float32, device="cpu")).numpy()


def checkpoint_groups(sweep):
    common = None
    for strategy in STRATEGIES:
        root = sweep / strategy
        config = json.loads((root / "config.json").read_text())
        expected = {
            "epsilon_strategy": strategy,
            "epsilon_decay_per_episode": EPSILON_MULTIPLIERS[strategy],
            "environment": BASELINE["environment"],
            "architecture": BASELINE["architecture"],
            "enable_wind": False,
        }
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Incompatible DQN configuration: {root}")
        settings = {key: value for key, value in config.items()
                    if key not in ("epsilon_strategy", "epsilon_decay_per_episode")}
        if common is None:
            common = settings
        elif common != settings:
            raise ValueError("The strategies must share the same resolved settings apart from epsilon decay.")
        seeds = config["training_seeds"]
        if len(seeds) < 2 or len(seeds) != len(set(seeds)):
            raise ValueError(f"{strategy} requires at least two distinct independently trained seeds.")
        if set(PROBE_SEEDS).intersection(seeds + config["evaluation_seeds"] + config["validation_seeds"]):
            raise ValueError("Probe reset seeds overlap a training or evaluation seed panel.")
        _, runs = load_runs(root, config)
        checkpoints = {
            seed: {item["step"]: item for item in runs[seed][1]["checkpoints"]} for seed in seeds
        }
        for step in sorted(checkpoints[seeds[0]]):
            members = [
                {
                    "training_seed": seed,
                    "checkpoint": str(root / runs[seed][0] / "checkpoints" / checkpoints[seed][step]["file"]),
                    "sha256": checkpoints[seed][step]["sha256"],
                }
                for seed in seeds
            ]
            if len({m["sha256"] for m in members}) != len(members):
                raise ValueError(f"{strategy} step {step} contains repeated checkpoint files.")
            yield strategy, step, members


def collect_probes():
    rng = np.random.default_rng(PROBE_ACTION_SEED)
    env = gym.make(BASELINE["environment"], enable_wind=False,
                   max_episode_steps=BASELINE["episode_limit"])
    probes = []
    try:
        for seed in PROBE_SEEDS:
            state, _ = env.reset(seed=seed)
            for step in range(STATES_PER_SEED):
                probes.append((seed, step, np.asarray(state, dtype=np.float32).copy()))
                if step + 1 < STATES_PER_SEED:
                    state, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
                    if terminated or truncated:
                        raise ValueError(f"Probe episode for seed {seed} ended before the panel was collected.")
    finally:
        env.close()
    return probes


def observe(estimator_type, groups, probes):
    states = np.stack([state for _, _, state in probes])
    rows, ensembles = [], []
    for strategy, step, members in groups:
        fingerprint = json.dumps([strategy, step, [(m["training_seed"], m["sha256"]) for m in members]])
        ensemble_id = f"{strategy}-{step:09d}-{sha256(fingerprint.encode()).hexdigest()[:16]}"
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            estimator = estimator_type([FrozenDQN(member["checkpoint"]) for member in members])
            result = estimator.estimate(states)
            q_mean, q_std = estimator.q_with_uncertainty(states)
        components = (result.epistemic, result.aleatoric, result.total)
        if not all(np.isfinite(values).all() for values in (*components, q_mean, q_std)):
            raise ValueError(f"Nonfinite uncertainty output for {ensemble_id}")
        if not np.allclose(result.total, result.epistemic + result.aleatoric, atol=1e-6):
            raise ValueError(f"Non-additive uncertainty output for {ensemble_id}")
        ensembles.append({"ensemble_id": ensemble_id, "strategy": strategy,
                          "training_steps": step, "members": members})
        seed_list = " ".join(str(member["training_seed"]) for member in members)
        for index, (probe_seed, probe_step, _) in enumerate(probes):
            rows.append((strategy, step, ensemble_id, seed_list, probe_seed, probe_step,
                         *(values[index] for values in components), *q_mean[index], *q_std[index]))
    return rows, ensembles


def write_csv(path, fields, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Completed sweep containing E1, E2 and E3")
    parser.add_argument("output", type=Path, help="New observer output directory")
    parser.add_argument("--probly-root", type=Path, default=Path(__file__).resolve().parents[3],
                        help="Checkout containing the Probly RL estimator")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    estimator_path = args.probly_root / "experiments/rl_uncertainty/uncertainty/ensemble.py"
    if not estimator_path.is_file():
        parser.error(f"Probly estimator not found: {estimator_path}")
    sys.path.insert(0, str(args.probly_root.resolve()))
    from experiments.rl_uncertainty.uncertainty import ensemble

    if Path(ensemble.__file__).resolve() != estimator_path.resolve():
        parser.error(f"Unexpected estimator module: {ensemble.__file__}")

    torch.set_num_threads(1)
    groups = list(checkpoint_groups(args.sweep.resolve()))
    probes = collect_probes()
    rows, ensembles = observe(ensemble.EnsembleEstimator, groups, probes)
    args.output.mkdir()
    probe_path = args.output / "probe_states.csv"
    write_csv(probe_path, ("probe_seed", "probe_step", *(f"state_{i}" for i in range(8))),
              ((seed, step, *(float(value) for value in state)) for seed, step, state in probes))
    write_csv(
        args.output / "uncertainty_observations.csv",
        ("strategy", "training_steps", "ensemble_id", "training_seeds", "probe_seed", "probe_step",
         "epistemic", "aleatoric", "total", *(f"q_mean_{i}" for i in range(4)),
         *(f"q_std_{i}" for i in range(4))),
        rows,
    )
    write_json(args.output / "observer_config.json", {
        "source_sweep": str(args.sweep.resolve()),
        "estimator": "Probly EnsembleEstimator",
        "estimator_source": str(estimator_path.resolve()),
        "estimator_source_sha256": digest(estimator_path),
        "observer_source_sha256": digest(Path(__file__)),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "inference_mode": True,
        "probe_environment": BASELINE["environment"],
        "probe_enable_wind": False,
        "probe_episode_limit": BASELINE["episode_limit"],
        "probe_reset_seeds": list(PROBE_SEEDS),
        "probe_action_policy": "Uniform integer over actions, independent of all checkpoint policies",
        "probe_action_rng": "NumPy default_rng (PCG64)",
        "probe_action_seed": PROBE_ACTION_SEED,
        "states_per_probe_seed": STATES_PER_SEED,
        "probe_states_sha256": digest(probe_path),
        "softmax_temperature": 1,
        "entropy_units": "nats",
        "aleatoric": "Mean entropy of members' softmax action scores",
        "epistemic": "Total minus aleatoric, measuring member disagreement in softmax action scores",
        "total": "Entropy of the average member softmax action scores",
        "q_std": "Population standard deviation across members, by action index",
        "ensembles": ensembles,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("probly", "torch", "numpy", "gymnasium", "Box2D")},
    })
    print(f"Saved {len(rows)} state observations for {len(ensembles)} ensembles in {args.output}")


if __name__ == "__main__":
    main()
