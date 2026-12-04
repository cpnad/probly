"""Opt-in CPU training for the matched three-member DQN exploration arms."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from run_baseline import digest, write_json
from train_dqn import BASELINE, DQN, ReplayBuffer, update_dqn

MEMBER_COUNT = 3
MODES = ("random", "disagreement")
TRAINER_MODES = (*MODES, "risk_aware")


@dataclass(frozen=True)
class RiskAware:
    """Scores in normalized observation units for discrete LunarLander-v3."""

    q_scale: float = 25.0
    uncertainty_weight: float = 1.0
    risk_weight: float = 2.0
    main_impulse: float = 0.06
    side_impulse: float = 0.02
    side_rotation: float = 0.08
    near_ground_height: float = 0.30
    descent_scale: float = 0.40
    edge_start: float = 0.70
    tilt_scale: float = 0.60

    def proxy(self, state):
        x, y, vx, vy, angle, omega, *_ = np.asarray(state, dtype=np.float64)
        side = np.array([0., -1., 0., 1.])
        main = np.array([0., 0., self.main_impulse, 0.])
        vx_after = vx + self.side_impulse * side - main * np.sin(angle)
        vy_after = vy + main * np.cos(angle)
        projected_angle = angle + 0.30 * omega - self.side_rotation * side
        projected_x = x + 0.30 * vx_after
        near_ground = np.clip(1 - y / self.near_ground_height, 0, 1)
        descent = np.clip(-vy_after / self.descent_scale, 0, 1)
        edge = np.clip((np.abs(projected_x) - self.edge_start) / (1 - self.edge_start), 0, 1)
        tilt = np.clip(np.abs(projected_angle) / self.tilt_scale, 0, 1)
        return (near_ground * (descent + tilt) + edge) / 3

    def score(self, state, mean_q, std_q):
        mean_q = np.asarray(mean_q, dtype=np.float64)
        std_q = np.asarray(std_q, dtype=np.float64)
        q_value = np.tanh((mean_q - np.max(mean_q)) / self.q_scale)
        uncertainty = np.tanh(std_q / self.q_scale)
        risk = self.proxy(state)
        return q_value, uncertainty, risk, q_value + self.uncertainty_weight * uncertainty - self.risk_weight * risk


RISK_AWARE = RiskAware()


@dataclass(frozen=True)
class StepSchedule:
    epsilon_decay_steps: int = 500
    target_sync_steps: int = 5000

    def __post_init__(self):
        if min(self.epsilon_decay_steps, self.target_sync_steps) < 1:
            raise ValueError("Both step schedule intervals must be positive.")

    def epsilon(self, elapsed_steps):
        return max(BASELINE["epsilon_min"], BASELINE["epsilon_start"]
                   * BASELINE["epsilon_decay_per_episode"] ** (elapsed_steps / self.epsilon_decay_steps))


class EnsembleMember:
    def __init__(self, initialization_seed, replay_seed):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(initialization_seed)
            self.online = DQN()
            self.target = DQN()
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=BASELINE["learning_rate"])
        self.replay_rng = random.Random(replay_seed)
        self.updates = 0

    @torch.inference_mode()
    def batch_q_values(self, states):
        return self.online(torch.as_tensor(states, dtype=torch.float32)).numpy()


def make_estimator(members):
    checkout = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(checkout))
    try:
        from experiments.rl_uncertainty.uncertainty.ensemble import EnsembleEstimator
    finally:
        sys.path.pop(0)
    return EnsembleEstimator(members)


def select_action(state, estimator, epsilon, mode, branch_rng, action_space, *,
                  on_action=None, on_risk=None):
    exploring = branch_rng.random() < epsilon
    if exploring and mode == "random":
        action = int(action_space.sample())
        if on_action is None:
            return action
    with torch.inference_mode():
        mean_q, std_q = estimator.q_with_uncertainty(np.asarray(state)[None, :])
    greedy = int(np.argmax(mean_q[0]))
    if not exploring:
        action = greedy
    elif mode == "disagreement":
        action = int(np.argmax(std_q[0]))
    elif mode == "risk_aware":
        scores = RISK_AWARE.score(state, mean_q[0], std_q[0])
        action = int(np.argmax(scores[-1]))
        if on_risk is not None:
            on_risk(action, greedy, int(np.argmax(std_q[0])), int(np.argmin(scores[2])),
                    *mean_q[0], *std_q[0], *(value for column in scores for value in column))
    if on_action is not None:
        on_action(epsilon, exploring, action, action != greedy, float(std_q[0, action]))
    return action


def member_seeds(seed):
    sequence = np.random.SeedSequence(seed)
    return [int(value) for value in sequence.generate_state(2 * MEMBER_COUNT)]


def train_ensemble(env, *, seed, max_steps, mode, on_step=None, on_episode=None,
                   on_action=None, schedule=None, on_sync=None, on_transition=None, on_risk=None):
    if mode not in TRAINER_MODES or max_steps < 1:
        raise ValueError("Choose a supported exploration mode and a positive step budget.")
    seeds = member_seeds(seed)
    members = [EnsembleMember(initial, replay)
               for initial, replay in zip(seeds[:MEMBER_COUNT], seeds[MEMBER_COUNT:])]
    estimator = make_estimator(members)
    branch_rng = random.Random(seed)
    env.action_space.seed(seed)
    config = BASELINE
    memory = ReplayBuffer(config["replay_capacity"])
    batch_size = config["batch_size"]
    loss_function = torch.nn.SmoothL1Loss()
    device = torch.device("cpu")
    epsilon = config["epsilon_start"]
    steps = 0
    episode = 0

    def log_action(*row):
        on_action(steps + 1, *row)

    def log_risk(*row):
        on_risk(steps + 1, *row)

    while steps < max_steps:
        state, _ = env.reset(seed=seed if episode == 0 else None)
        episode += 1
        total_reward = 0.0
        for length in range(1, config["episode_limit"] + 1):
            if schedule is not None:
                epsilon = schedule.epsilon(steps)
            action = select_action(state, estimator, epsilon, mode, branch_rng, env.action_space,
                                   on_action=log_action if on_action is not None else None,
                                   on_risk=log_risk if on_risk is not None else None)
            next_state, reward, terminated, truncated, _ = env.step(action)
            mask_bootstrap = terminated or (truncated and config["mask_truncation"])
            memory.add(state, action, reward, next_state, mask_bootstrap)
            if on_transition is not None:
                on_transition(steps + 1, state, action, next_state, reward, terminated, truncated)
            if len(memory) >= batch_size:
                for member in members:
                    batch = memory.sample(batch_size, rng=member.replay_rng)
                    update_dqn(member.online, member.target, member.optimizer, loss_function,
                               batch, gamma=config["gamma"], device=device)
                    member.updates += 1
            steps += 1
            state = next_state
            total_reward += reward
            episode_end = terminated or truncated or length == config["episode_limit"]
            budget_end = steps == max_steps
            sync = (steps % schedule.target_sync_steps == 0 if schedule is not None
                    else episode_end and episode % config["target_sync_episodes"] == 0)
            if sync:
                for member in members:
                    member.target.load_state_dict(member.online.state_dict())
                if on_sync is not None:
                    on_sync(steps)
            if (episode_end or budget_end) and on_episode is not None:
                on_episode(episode, steps, total_reward, length, terminated, truncated,
                           not episode_end, epsilon, *(member.updates for member in members))
            if on_step is not None:
                on_step(steps, members)
            if episode_end or budget_end:
                break
        if schedule is None and not budget_end:
            epsilon = max(config["epsilon_min"], epsilon * config["epsilon_decay_per_episode"])
    return members


def run(output, *, seed, max_steps, mode, checkpoint_interval, schedule=None, on_transition=None):
    if mode not in TRAINER_MODES or min(max_steps, checkpoint_interval) < 1 or seed < 0:
        raise ValueError("Use a supported exploration mode, nonnegative seed, and positive step counts.")
    output.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = member_seeds(seed)
    write_json(output / "config.json", {
        **BASELINE, "training_seed": seed, "training_steps": max_steps,
        "checkpoint_interval": checkpoint_interval, "exploration_mode": mode,
        **({"risk_aware": asdict(RISK_AWARE)} if mode == "risk_aware" else {}),
        **({"step_schedule": asdict(schedule), "training_csv_epsilon": "epsilon on the last action of the episode"}
           if schedule is not None else {}),
        "exploration_diagnostics": {
            "file": "exploration.csv",
            "step": "One-based index of the environment transition about to be taken",
            "exploration_branch": "True if the epsilon branch fired",
            "q_std": "Population standard deviation of the selected action's online Q-values",
            "greedy_reference": "Mean Q on the same state and member weights, lowest action index on ties",
        },
        "member_initialization_seeds": seeds[:MEMBER_COUNT],
        "member_replay_seeds": seeds[MEMBER_COUNT:],
        "device": "cpu", "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": True,
        "packages": {name: version(name) for name in ("gymnasium", "Box2D", "torch", "probly", "numpy")},
        "python": sys.version, "platform": platform.platform(),
        "source_sha256": {name: digest(Path(__file__).with_name(name))
                          for name in ("train_ensemble_dqn.py", "train_dqn.py")},
    })
    checkpoints = []
    metadata = {"status": "running", "command": sys.orig_argv, "checkpoints": checkpoints}
    sync_steps = []
    if schedule is not None:
        metadata["target_sync_steps"] = sync_steps
    write_json(output / "run.json", metadata)

    def checkpoint(step, members):
        if step % checkpoint_interval and step != max_steps:
            return
        for index, member in enumerate(members):
            directory = output / "checkpoints" / f"member-{index:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"step-{step:09d}.pth"
            with path.open("xb") as stream:
                torch.save(member.online.state_dict(), stream)
            checkpoints.append({"member": index, "step": step, "file": str(path.relative_to(output)),
                                "sha256": digest(path), "optimizer_updates": member.updates})
        write_json(output / "run.json", metadata)

    started = perf_counter()
    try:
        env = gym.make(BASELINE["environment"], enable_wind=BASELINE["enable_wind"],
                       max_episode_steps=BASELINE["episode_limit"])
        try:
            with (ExitStack() as stack,
                  (output / "training.csv").open("x", newline="") as stream,
                  (output / "exploration.csv").open("x", newline="") as diagnostics):
                writer = csv.writer(stream)
                action_writer = csv.writer(diagnostics)
                action_writer.writerow(("environment_step", "epsilon", "exploration_branch",
                                        "selected_action", "differs_from_greedy_mean_q",
                                        "selected_action_q_std"))
                writer.writerow(("episode", "training_steps", "return", "length", "terminated",
                                 "truncated", "budget_cutoff", "epsilon",
                                 *(f"updates_member_{index:02d}" for index in range(MEMBER_COUNT))))
                risk_log = None
                if mode == "risk_aware":
                    risk_log = csv.writer(stack.enter_context(
                        (output / "risk_exploration.csv").open("x", newline="")))
                    risk_log.writerow(
                        ("environment_step", "selected_action", "greedy_action",
                         "highest_disagreement_action", "lowest_proxy_risk_action",
                         *(f"{field}_{action}" for field in
                           ("q_mean", "q_std", "scaled_q", "scaled_uncertainty", "risk", "score")
                           for action in range(4))))
                members = train_ensemble(env, seed=seed, max_steps=max_steps, mode=mode,
                                         on_step=checkpoint, on_episode=lambda *row: writer.writerow(row),
                                         on_action=lambda *row: action_writer.writerow(row),
                                         on_risk=(lambda *row: risk_log.writerow(row))
                                         if risk_log is not None else None,
                                         schedule=schedule, on_transition=on_transition,
                                         on_sync=sync_steps.append if schedule is not None else None)
        finally:
            env.close()
        metadata.update(status="completed", training_steps=max_steps,
                        member_updates=[member.updates for member in members])
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        raise
    finally:
        metadata["wall_seconds"] = perf_counter() - started
        write_json(output / "run.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New run directory")
    parser.add_argument("--mode", choices=TRAINER_MODES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--checkpoint-interval", type=int, required=True)
    args = parser.parse_args()
    run(args.output, seed=args.seed, max_steps=args.steps, mode=args.mode,
        checkpoint_interval=args.checkpoint_interval)


if __name__ == "__main__":
    main()
