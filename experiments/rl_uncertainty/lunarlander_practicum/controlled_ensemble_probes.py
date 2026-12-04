"""Fixed physical probe states and action-response diagnostics for the controlled sweep."""
import csv
import gzip

import gymnasium as gym
import numpy as np
import torch

from analyze_ensemble_timeouts import STATES, outcome

PROBE_SOURCE = "Results/20261202-ensemble-timeout-diagnosis-01/trajectory_steps.csv.gz"
REGIMES = ("low_stable", "near_pad_descent")
PROBES_PER_REGIME = 6
ACTION_STEPS = 4
HORIZON = 100


def state_regime(state):
    x, y, vx, vy, angle, _, left, right = state
    if abs(x) > .24 or left or right:
        return "other"
    if .025 <= y <= .18 and abs(vx) <= .15 and abs(vy) <= .10 and abs(angle) <= .20:
        return "low_stable"
    if .05 <= y <= .30 and -.45 <= vy <= -.15 and abs(vx) <= .25 and abs(angle) <= .25:
        return "near_pad_descent"
    return "other"


def experience_flags(state, next_state):
    def instability(s):
        return max(abs(s[2]), abs(s[3]), abs(s[4]))

    before, after = instability(state), instability(next_state)
    recovery = before >= .40 and after <= before - .025
    stabilization = before >= .15 and after < .15
    next_regime = state_regime(next_state)
    return recovery, stabilization, next_regime == "low_stable", next_regime == "near_pad_descent"


class ExperienceLog:
    """Count fixed per-transition proxies in each checkpoint window."""
    names = ("recovery", "stabilization_entry", "low_altitude_hover_like", "near_pad_descent")

    def __init__(self, checkpoints):
        self.checkpoints = set(checkpoints)
        self.windows = []
        self.counts = [0] * len(self.names)
        self.last = 0

    def __call__(self, step, state, action, next_state, reward, terminated, truncated):
        flags = experience_flags(state, next_state)
        for i, flag in enumerate(flags):
            self.counts[i] += bool(flag)
        if step in self.checkpoints:
            self.windows.append({"training_steps": step, "window_steps": step-self.last,
                                 **{f"{name}_fraction": n/(step-self.last)
                                    for name, n in zip(self.names, self.counts)}})
            self.last = step
            self.counts = [0] * len(self.names)


def build_probes(path):
    counts = dict.fromkeys(REGIMES, 0)
    probes = []
    current = None
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["mode"], row["training_seed"]) != ("random", "0"):
                continue
            reset = int(row["reset_seed"])
            if reset != current:
                current, prefix, selected = reset, [], set()
            state = np.array([float(row[name]) for name in STATES], dtype=np.float32)
            regime = state_regime(state)
            if (len(prefix) >= 100 and regime in counts and regime not in selected
                    and counts[regime] < PROBES_PER_REGIME):
                probes.append({"probe_id": len(probes), "regime": regime, "reset_seed": reset,
                               "prefix_actions": prefix.copy(), "state": state.tolist()})
                counts[regime] += 1
                selected.add(regime)
                if all(n == PROBES_PER_REGIME for n in counts.values()):
                    break
            prefix.append(int(row["action"]))
    if any(n != PROBES_PER_REGIME for n in counts.values()):
        raise ValueError(f"Fixed probe selection did not reach its declared quota: {counts}")
    return probes


@torch.inference_mode()
def probe_responses(probes, reference):
    """Apply the candidate briefly, then use an identical historical continuation policy."""
    env = gym.make("LunarLander-v3", enable_wind=False, max_episode_steps=1000)
    responses = []
    try:
        for probe in probes:
            for action in range(4):
                obs, _ = env.reset(seed=probe["reset_seed"])
                for prior in probe["prefix_actions"]:
                    obs, _, terminated, truncated, _ = env.step(prior)
                    if terminated or truncated:
                        raise ValueError("Probe reconstruction ended prematurely.")
                if not np.array_equal(obs, np.asarray(probe["state"], dtype=np.float32)):
                    raise ValueError("Probe reconstruction differs from its archived observation.")
                initial_y = float(obs[1])
                early_delta = 0.0
                for i in range(HORIZON):
                    if i < ACTION_STEPS:
                        chosen = action
                    else:
                        q, _ = reference.q_with_uncertainty(obs[None, :])
                        chosen = int(np.argmax(q[0]))
                    obs, _, terminated, truncated, _ = env.step(chosen)
                    if i < ACTION_STEPS:
                        early_delta = float(obs[1])-initial_y
                    if terminated or truncated:
                        break
                lander = env.unwrapped
                end = outcome(terminated, truncated, lander.game_over, abs(obs[0]) >= 1, not lander.lander.awake)
                delta_y = float(obs[1])-initial_y
                if end == "landing":
                    label = "landed"
                elif end in ("crash", "out_of_bounds"):
                    label = end
                elif terminated or truncated:
                    label = "other"
                elif abs(obs[0]) <= .24 and delta_y <= -.04:
                    label = "near_pad_descent"
                elif abs(obs[0]) <= .24 and delta_y >= -.02 and not (obs[6] or obs[7]):
                    label = "sustained_flight"
                else:
                    label = "other"
                motion = ("braking_or_level" if early_delta >= -.004 else
                          "descending" if early_delta <= -.008 else "intermediate")
                responses.append({"probe_id": probe["probe_id"], "action": action,
                                  "response": label, "initial_motion": motion, "altitude_change": delta_y,
                                  "early_altitude_change": early_delta, "horizon_steps": i+1})
    finally:
        env.close()
    return responses


@torch.inference_mode()
def score_probes(estimator, probes, responses):
    states = np.array([probe["state"] for probe in probes], dtype=np.float32)
    means, spreads = estimator.q_with_uncertainty(states)
    rows = []
    labels = {(r["probe_id"], r["action"]): r for r in responses}
    for i, probe in enumerate(probes):
        ranking = np.argsort(-means[i], kind="stable")
        for rank, action in enumerate(ranking, 1):
            response = labels[probe["probe_id"],action]
            rows.append({"probe_id": probe["probe_id"], "regime": probe["regime"],
                         "action": int(action), "rank": rank, "q_mean": float(means[i,action]),
                         "q_std": float(spreads[i,action]),
                         "margin_from_greedy": float(means[i,ranking[0]]-means[i,action]),
                         "response": response["response"], "initial_motion": response["initial_motion"]})
    return rows
