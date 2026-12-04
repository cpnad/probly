"""Train and evaluate a step-matched baseline DQN."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import os
import platform
import subprocess
import shutil
import sys
import time
from importlib.metadata import version

import gymnasium as gym
import numpy as np
import torch

from train_dqn import BASELINE, DQN, resolve_device, train

EPSILON_MULTIPLIERS = {
    "E1": BASELINE["epsilon_decay_per_episode"],
    "E2": 0.998,
    "E3": 0.990,
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path, step, scenario, seeds, writer, *, config=BASELINE):
    agent = DQN()
    agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    agent.eval()
    wind = config.get("wind_evaluation", {"wind_power": 15.0, "turbulence_power": 1.5})
    env = gym.make(config["environment"],
                   enable_wind=scenario == "wind" or config["enable_wind"],
                   max_episode_steps=config["episode_limit"], **wind)
    try:
        with torch.inference_mode():
            for episode, seed in enumerate(seeds, 1):
                state, _ = env.reset(seed=seed)
                total = 0.0
                for length in range(1, config["episode_limit"] + 1):
                    action = agent(torch.as_tensor(state, dtype=torch.float32)).argmax().item()
                    state, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    if terminated or truncated:
                        break
                lander = env.unwrapped
                collision = bool(lander.game_over)
                out_of_bounds = bool(abs(state[0]) >= 1)
                sleeping = not lander.lander.awake
                if terminated and collision:
                    outcome = "crash"
                elif terminated and out_of_bounds:
                    outcome = "out_of_bounds"
                elif terminated and sleeping:
                    outcome = "landing"
                elif truncated and not terminated:
                    outcome = "timeout"
                else:
                    outcome = "unknown"
                writer.writerow((path.name, step, scenario, episode, seed, total,
                                 length, terminated, truncated, outcome,
                                 collision, out_of_bounds, sleeping))
    finally:
        env.close()


def run(root, config, seed):
    device = resolve_device(config.get("device", "cpu"))
    torch.set_num_threads(config["torch_threads"])
    torch.use_deterministic_algorithms(config.get("deterministic_algorithms", True))
    for attempt in range(1, 10000):
        run_dir = root / f"seed-{seed:04d}-attempt-{attempt:02d}"
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("No available run directory")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir()
    hardware = platform.processor()
    if sys.platform == "darwin":
        probe = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                               capture_output=True, text=True)
        if probe.returncode == 0:
            hardware = probe.stdout.strip()
    meta = {
        "training_seed": seed, "command": sys.orig_argv,
        "config_sha256": digest(root / "config.json"),
        "python": sys.version, "platform": platform.platform(),
        "architecture": platform.machine(), "device": device.type,
        "hardware": hardware,
        "evaluation_device": "cpu",
        "mps_cpu_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "shared_machine": config["shared_machine"],
        "packages": {name: version(name) for name in ("gymnasium", "Box2D", "numpy", "torch", "pygame-ce")},
        "status": "running", "checkpoints": [],
    }
    write_json(run_dir / "run.json", meta)
    checkpoint_seconds = 0.0
    try:
        with (run_dir / "training.csv").open("w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(("episode", "training_steps", "return", "length", "terminated",
                             "truncated", "budget_cutoff", "epsilon", "optimizer_updates",
                             "mean_loss", "nonfinite_loss_count"))
            losses = []

            def log_episode(*row):
                mean_loss = ""
                nonfinite_count = 0
                if losses:
                    values = torch.stack(losses).cpu().numpy()
                    finite = np.isfinite(values)
                    nonfinite_count = int(len(values) - finite.sum())
                    if finite.any():
                        mean_loss = float(values[finite].mean(dtype=np.float64))
                writer.writerow((*row, mean_loss, nonfinite_count))
                losses.clear()

            def checkpoint(step, agent):
                nonlocal checkpoint_seconds
                if step % config["checkpoint_interval"] and step != config["training_steps"]:
                    return
                if device.type == "mps":
                    torch.mps.synchronize()
                started = time.perf_counter()
                path = checkpoint_dir / f"step-{step:09d}.pth"
                torch.save({name: value.cpu() for name, value in agent.state_dict().items()}, path)
                meta["checkpoints"].append({"step": step, "file": path.name, "sha256": digest(path)})
                if step == config["training_steps"]:
                    meta["final_model"] = str(path.relative_to(run_dir))
                log.flush()
                write_json(run_dir / "run.json", meta)
                print(f"seed {seed}, checkpoint {step}", flush=True)
                checkpoint_seconds += time.perf_counter() - started

            env = gym.make(config["environment"], enable_wind=config["enable_wind"],
                           max_episode_steps=config["episode_limit"])
            try:
                started = time.perf_counter()
                train(env, seed=seed, max_steps=config["training_steps"],
                      on_episode=log_episode, on_loss=losses.append,
                      on_step=checkpoint, device=device.type, config=config)
                if device.type == "mps":
                    torch.mps.synchronize()
                meta["training_seconds"] = time.perf_counter() - started - checkpoint_seconds
                meta["steps_per_second"] = config["training_steps"] / meta["training_seconds"]
                meta["checkpoint_seconds"] = checkpoint_seconds
            finally:
                env.close()

        started = time.perf_counter()
        with torch.random.fork_rng(devices=[]), (run_dir / "evaluation.csv").open("w", newline="") as log:
            writer = csv.writer(log)
            writer.writerow(("checkpoint", "training_steps", "scenario", "episode", "reset_seed",
                             "return", "length", "terminated", "truncated", "outcome",
                             "collision", "out_of_bounds", "sleeping"))
            for item in meta["checkpoints"]:
                path, step = checkpoint_dir / item["file"], item["step"]
                evaluate(path, step, "standard", config["evaluation_seeds"], writer, config=config)
                if step == config["training_steps"] and config.get("evaluate_wind_at_final", True):
                    evaluate(path, step, "wind", config["evaluation_seeds"], writer, config=config)
                log.flush()
                print(f"seed {seed}, evaluated {step}", flush=True)
        meta["evaluation_seconds"] = time.perf_counter() - started
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(run_dir / "run.json", meta)


def initialize(root, *, device, smoke, shared_machine, epsilon_strategy=None,
               comparison_overrides=None):
    root.mkdir()
    source_dir = root / "source"
    source_dir.mkdir()
    sources = ["train_dqn.py", "run_baseline.py", "summarize_baseline.py", "README.md"]
    if comparison_overrides is not None:
        sources.extend(("run_epsilon_sweep.py", "compare_epsilon.py"))
    for filename in sources:
        shutil.copy2(Path(__file__).with_name(filename), source_dir)
    config = {
        **BASELINE, "device": device, "algorithm": "DQN", "replay_sampling": "uniform without replacement",
        "optimizer_updates_per_step": 1, "replay_warmup": BASELINE["batch_size"],
        "training_steps": 65 if smoke else 200_000,
        "checkpoint_interval": 63 if smoke else 25_000,
        "checkpoint_selection": "final",
        "epsilon_schedule": "multiply after each completed episode, with a floor",
        "loss_logging": "mean of finite optimizer losses per episode, with nonfinite count",
        "training_seeds": [0] if smoke else list(range(5, 10)),
        "validation_seeds": list(range(1000, 1020)),
        "evaluation_seeds": [1000] if smoke else list(range(2000, 2050)),
        "evaluation_split": "smoke" if smoke else "held-out",
        "evaluation_policy": "greedy argmax, epsilon=0",
        "evaluation_device": "cpu", "deterministic_algorithms": True,
        "wind_evaluation": {"wind_power": 15.0, "turbulence_power": 1.5},
        "sample_efficiency_threshold": 200,
        "torch_threads": 1, "shared_machine": shared_machine,
        "source_sha256": {path.name: digest(path) for path in source_dir.iterdir()},
    }
    if epsilon_strategy is not None:
        config.update(epsilon_strategy=epsilon_strategy,
                      epsilon_decay_per_episode=EPSILON_MULTIPLIERS[epsilon_strategy])
        if smoke:
            config.update(training_steps=512, checkpoint_interval=128,
                          training_seeds=[0, 1], evaluation_seeds=[1000, 1001])
        else:
            config.update(training_seeds=list(range(5)),
                          evaluation_seeds=config["validation_seeds"],
                          evaluation_split="validation")
    config.update(comparison_overrides or {})
    write_json(root / "config.json", config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"),
                        help="Training device for a new experiment (default: cpu)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epsilon-strategy", choices=EPSILON_MULTIPLIERS,
                        help="Select an episode-based schedule for a new experiment")
    args = parser.parse_args()
    config_path = args.experiment / "config.json"
    if args.init:
        initialize(args.experiment, device=args.device or "cpu", smoke=args.smoke,
                   shared_machine=not args.smoke, epsilon_strategy=args.epsilon_strategy)
    else:
        if args.device is not None:
            parser.error("Set --device when initializing the experiment")
        if args.epsilon_strategy is not None:
            parser.error("Set --epsilon-strategy when initializing the experiment")
        config = json.loads(config_path.read_text())
        if args.seed not in config["training_seeds"]:
            parser.error("Select a seed listed in the experiment config")
        for filename in ("train_dqn.py", "run_baseline.py"):
            if digest(Path(__file__).with_name(filename)) != config["source_sha256"][filename]:
                parser.error(f"Source differs from the experiment snapshot: {filename}")
        run(args.experiment, config, args.seed)


if __name__ == "__main__":
    main()
