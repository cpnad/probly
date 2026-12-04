"""Diagnose timeouts from frozen final ensemble checkpoints on matched reset seeds."""
import argparse
from collections import Counter
import csv
import gzip
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from observe_uncertainty import FrozenDQN, write_csv
from run_baseline import digest, write_json
from run_ensemble_comparison import checkpoint_paths
from train_ensemble_dqn import make_estimator, MODES

SOURCE = Path(__file__).parent / "Results/20261201-ensemble-comparison-validation-01"
SEEDS = tuple(range(4000, 4100))
LIMIT = 1000
FINAL = 200_000
TRAINING_SEEDS = tuple(range(5))
STATES = ("x", "altitude", "vx", "vy", "angle", "angular_velocity", "left_contact", "right_contact")
OUTCOMES = ("landing", "crash", "out_of_bounds", "timeout", "unknown")
TYPES = ("ground_contact_stall", "repeated_approaches", "drifting", "oscillating", "hovering", "other")
LATE = 250


def outcome(terminated, truncated, collision, outside, sleeping):
    if terminated:
        if collision:
            return "crash"
        if outside:
            return "out_of_bounds"
        return "landing" if sleeping else "unknown"
    return "timeout" if truncated else "unknown"


def verify_time_limit():
    class NeverEnds(gym.Env):
        def step(self, action):
            return None, 0, False, False, {}

    env = gym.wrappers.TimeLimit(NeverEnds(), LIMIT)
    env.reset(seed=0)
    for step in range(1, LIMIT + 1):
        _, _, terminated, truncated, _ = env.step(0)
        assert not terminated and truncated == (step == LIMIT)
    cases = [((True, True, True, True, True), "crash"),
             ((True, True, False, True, True), "out_of_bounds"),
             ((True, True, False, False, True), "landing"),
             ((False, True, False, False, False), "timeout"),
             ((True, False, False, False, False), "unknown")]
    assert all(outcome(*flags) == expected for flags, expected in cases)


def approach_count(states):
    armed, count = False, 0
    for x, y, _, vy, *_ in states[100:]:
        if y >= .22:
            armed = True
        elif armed and y <= .12:
            count += abs(x) <= .24 and vy <= -.03
            armed = False
    return count


def features(states, tolerance=1.0):
    late = states[-LATE:]
    xy = late[:, :2]
    smooth = xy[:250].reshape(25, 10, 2).mean(axis=1)
    increments = np.diff(smooth, axis=0)
    ranges = np.ptp(xy, axis=0)
    net = smooth[-1] - smooth[0]
    travel = np.abs(increments).sum(axis=0)
    reversals = []
    for increments_axis in increments.T:
        nonzero = np.sign(increments_axis[np.abs(increments_axis) >= .008 * tolerance])
        reversals.append(int(np.count_nonzero(nonzero[1:] != nonzero[:-1])))
    speed = np.abs(late[:, 2:4]).mean(axis=0)
    contact = (late[:, 6:] > 0).any(axis=1).mean()
    both = (late[:, 6:] > 0).all(axis=1).mean()
    approaches = approach_count(states)
    if both >= .8:
        label = "ground_contact_stall"
    elif approaches >= 2:
        label = "repeated_approaches"
    elif np.any((np.abs(net) >= .18 * tolerance) & (np.abs(net) >= .65 * travel)):
        label = "drifting"
    elif any(r >= 3 and extent >= .12 * tolerance for r, extent in zip(reversals, ranges)):
        label = "oscillating"
    elif contact <= .05 and np.all(ranges <= .15 * tolerance) and np.all(speed <= .10 * tolerance):
        label = "hovering"
    else:
        label = "other"
    return {"timeout_type": label, "approach_count": int(approaches),
            "late_altitude_median": np.median(late[:, 1]), "late_x_median": np.median(late[:, 0]),
            "late_x_range": ranges[0], "late_altitude_range": ranges[1],
            "late_x_net_shift": net[0], "late_altitude_net_shift": net[1],
            "late_mean_abs_vx": speed[0], "late_mean_abs_vy": speed[1],
            "late_any_contact_fraction": contact, "late_both_contacts_fraction": both,
            "late_x_reversals": reversals[0], "late_altitude_reversals": reversals[1]}


def rollout(env, estimator, seed, prefix, writer):
    obs, _ = env.reset(seed=seed)
    states, actions, reward_sum = [obs], [], 0.0
    for step in range(1, LIMIT + 1):
        q, spread = estimator.q_with_uncertainty(obs[None, :])
        action = int(np.argmax(q[0]))
        next_obs, reward, terminated, truncated, _ = env.step(action)
        assert truncated == (step == LIMIT)
        writer.writerow((*prefix, step, *obs, action, *q[0], *spread[0], reward,
                         terminated, truncated))
        actions.append(action)
        states.append(next_obs)
        reward_sum += reward
        obs = next_obs
        if terminated or truncated:
            break
    lander = env.unwrapped
    collision, outside, sleeping = bool(lander.game_over), bool(abs(obs[0]) >= 1), not lander.lander.awake
    result = {"mode": prefix[0], "training_seed": prefix[1], "reset_seed": seed,
              "return": reward_sum, "length": len(actions),
              "outcome": outcome(terminated, truncated, collision, outside, sleeping),
              "terminated": terminated, "truncated": truncated, "body_contact": collision,
              "out_of_bounds": outside, "sleeping": sleeping,
              **{f"final_{key}": val for key, val in zip(STATES, obs)}}
    return result, np.stack(states), actions


def table(path, rows):
    write_csv(path, list(rows[0]), (row.values() for row in rows))


def reports(output, episodes, timeouts, training_seeds):
    per_seed = []
    for mode in MODES:
        for seed in training_seeds:
            panel = [r for r in episodes if (r["mode"], r["training_seed"]) == (mode, seed)]
            scored = [r for r in timeouts if (r["mode"], r["training_seed"]) == (mode, seed)]
            ends = Counter(r["outcome"] for r in panel)
            types = Counter(r["timeout_type"] for r in scored)
            per_seed.append({"mode": mode, "training_seed": seed, "episodes": len(panel),
                             "mean_return": mean(r["return"] for r in panel),
                             "mean_length": mean(r["length"] for r in panel),
                             **{f"{o}_rate": ends[o]/len(panel) for o in OUTCOMES},
                             **{f"{t}_rate_all": types[t]/len(panel) for t in TYPES},
                             **{f"{t}_share_timeouts": types[t]/len(scored) if scored else "" for t in TYPES}})
    table(output/"per_training_seed.csv", per_seed)
    summary = []
    for key in list(per_seed[0])[3:]:
        control, guided = ([r[key] for r in per_seed if r["mode"] == mode] for mode in MODES)
        deltas = [b-a for a,b in zip(control,guided) if a != "" and b != ""]
        sd = stdev(deltas) if len(deltas)>1 else None
        # The full panel has five pairs. Do not assign an interval to smaller subsets.
        margin = 2.776445 * sd / np.sqrt(5) if len(deltas)==5 else None
        summary.append({"metric": key,
                        "random_mean": mean([x for x in control if x != ""]) if any(x != "" for x in control) else "",
                        "guided_mean": mean([x for x in guided if x != ""]) if any(x != "" for x in guided) else "",
                        "paired_seed_count": len(deltas),
                        "guided_minus_random": mean(deltas) if deltas else "",
                        "paired_sample_sd": sd,
                        "paired_t95_lower": mean(deltas)-margin if margin is not None else "",
                        "paired_t95_upper": mean(deltas)+margin if margin is not None else ""})
    table(output/"aggregate.csv", summary)


def visualize(output, reps):
    from matplotlib import pyplot as plt
    keys = list(reps)
    if not keys:
        return
    fig, axes = plt.subplots(len(TYPES), 2, figsize=(11, 12), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    for row, category in enumerate(TYPES):
        for col, mode in enumerate(MODES):
            ax = axes[row, col]
            if (mode, category) not in reps:
                ax.set_axis_off()
                continue
            ep, states, _ = reps[mode, category]
            ax.plot(states[:, 1], label="Altitude", color="#be512a")
            ax.plot(states[:, 0], label="Horizontal position", color="#245d9c", alpha=.85)
            ax.axvspan(751, 1000, color="grey", alpha=.12)
            ax.axhline(0, color="grey", lw=.6)
            ax.set_title(f"{mode} / {category.replace('_',' ')} · train {ep['training_seed']}, reset {ep['reset_seed']}", fontsize=9)
    fig.supxlabel("Environment step")
    fig.supylabel("Normalized LunarLander observation")
    fig.legend(*axes[next(i for i,t in enumerate(TYPES) if any((m,t) in reps for m in MODES)),
                         next(j for j,m in enumerate(MODES) if (m,next(t for t in TYPES if any((k,t) in reps for k in MODES))) in reps)].get_legend_handles_labels(),
               loc="outside upper center", ncols=2)
    fig.savefig(output/"representative_trajectories.png", dpi=150)
    plt.close(fig)


def render_examples(output, reps):
    from PIL import Image
    order = ("hovering", "oscillating", "drifting", "repeated_approaches", "other", "ground_contact_stall")
    selected = [reps["disagreement", name] for name in order if ("disagreement", name) in reps][:3]
    records = []
    for ep, original, actions in selected:
        name = f"guided-{ep['timeout_type']}-train{ep['training_seed']}-reset{ep['reset_seed']}.gif"
        try:
            env = gym.make("LunarLander-v3", enable_wind=False, max_episode_steps=LIMIT, render_mode="rgb_array")
            try:
                obs, _ = env.reset(seed=ep["reset_seed"])
                assert np.array_equal(obs, original[0])
                frames = []
                for i, action in enumerate(actions, 1):
                    obs, _, _, _, _ = env.step(action)
                    assert np.array_equal(obs, original[i])
                    if i % 5 == 0:
                        image = Image.fromarray(env.render()).resize((360, 240))
                        frames.append(image)
            finally:
                env.close()
            frames[0].save(output/name, save_all=True, append_images=frames[1:], duration=100, loop=0)
            records.append({"file": name, "status": "verified exact state replay", "episode": ep["reset_seed"]})
        except Exception as error:
            records.append({"file": name, "status": "unavailable", "reason": repr(error)})
    write_json(output/"rollouts.json", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify_time_limit()
    assert version("gymnasium") == "1.4.0"
    prior = json.loads((SOURCE/"config.json").read_text())
    assert prior["training_seeds"] == list(TRAINING_SEEDS)
    seeds = (3998, 3999) if args.smoke else SEEDS
    training = (0,) if args.smoke else TRAINING_SEEDS
    assert not set(seeds).intersection((*TRAINING_SEEDS, *prior["evaluation_reset_seeds"]))
    args.output.mkdir()
    output = args.output
    torch.set_num_threads(1)
    manifest = {}
    groups = []
    for mode in MODES:
        for seed in training:
            run = SOURCE/mode/f"seed-{seed:04d}-attempt-01"
            cfg = json.loads((run/"config.json").read_text())
            meta = json.loads((run/"run.json").read_text())
            assert (cfg["environment"], cfg["episode_limit"], cfg["enable_wind"]) == ("LunarLander-v3", LIMIT, False)
            assert cfg["training_seed"] == seed and cfg["exploration_mode"] == mode
            assert meta["status"] == "completed" and meta["training_steps"] == FINAL
            entries = [item for item in meta["checkpoints"] if item["step"] == FINAL]
            paths = checkpoint_paths(run, FINAL, entries)
            manifest[f"{mode}/{seed}"] = [{"path": str(path.resolve()), "sha256": digest(path)} for path in paths]
            groups.append((mode, seed, paths))
    write_json(output/"config.json", {
        "source": str(SOURCE.resolve()), "source_config_sha256": digest(SOURCE/"config.json"),
        "script_sha256": digest(Path(__file__)), "checkpoints": manifest,
        "training_seeds": training, "evaluation_reset_seeds": seeds, "checkpoint_steps": FINAL,
        "epsilon": 0, "policy": "Greedy mean Q; lowest index breaks ties", "learning": False,
        "environment": "LunarLander-v3", "enable_wind": False, "episode_limit": LIMIT,
        "telemetry": "Pre-action normalized observation and per-action mean Q / population Q std; episode CSV includes final observation.",
        "timeout_rules": {
            "priority": list(TYPES), "late_steps": LATE,
            "ground_contact_stall": "Both legs in contact >=80% of last 250 steps",
            "repeated_approaches": "At least two descents after step 100 from altitude >=.22 to <=.12 near pad (abs(x)<=.24, vy<=-.03)",
            "drifting": "Late x or altitude net shift >=.18, at least 65% of smoothed path length in that axis",
            "oscillating": "Late x or altitude range >=.12 and at least three direction reversals; 10-step averages and .008 minimum move",
            "hovering": "Late x and altitude ranges <=.15, mean absolute vx and vy <=.10, any leg contact <=5%",
            "other": "None of the above",
            "sensitivity": "Scale movement thresholds 0.8 or 1.2; keep contact, reversal count and approach criteria fixed",
        },
        "packages": {name:version(name) for name in ("gymnasium","Box2D","probly","numpy","torch","matplotlib","Pillow")},
    })
    episodes, timeouts, reps = [], [], {}
    started = perf_counter()
    env = gym.make("LunarLander-v3", enable_wind=False, max_episode_steps=LIMIT)
    assert env.spec.max_episode_steps == LIMIT
    try:
        with gzip.open(output/"trajectory_steps.csv.gz", "xt", newline="", compresslevel=3) as stream:
            writer = csv.writer(stream)
            writer.writerow(("mode","training_seed","reset_seed","environment_step",*STATES,
                             "action",*(f"q_mean_{i}" for i in range(4)),*(f"q_std_{i}" for i in range(4)),
                             "reward","terminated","truncated"))
            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                for mode, seed, paths in groups:
                    estimator = make_estimator([FrozenDQN(path) for path in paths])
                    for reset in seeds:
                        ep, states, actions = rollout(env, estimator, reset, (mode,seed,reset), writer)
                        if ep["outcome"] == "timeout":
                            scores = features(states)
                            ep["timeout_type"] = scores["timeout_type"]
                            timeouts.append({**ep, **scores, "type_tolerance_0_8": features(states,.8)["timeout_type"],
                                             "type_tolerance_1_2": features(states,1.2)["timeout_type"]})
                            reps.setdefault((mode,ep["timeout_type"]), (ep, states, actions))
                        else:
                            ep["timeout_type"] = ""
                        episodes.append(ep)
                    print(f"Completed {mode}, training seed {seed}: {len(seeds)} resets", flush=True)
    finally:
        env.close()
    write_json(output/"runtime.json", {"evaluation_wall_seconds": perf_counter()-started})
    table(output/"episodes.csv", episodes)
    if timeouts:
        table(output/"timeout_features.csv", timeouts)
    reports(output, episodes, timeouts, training)
    visualize(output, reps)
    if not args.smoke:
        render_examples(output, reps)
    assert all(digest(Path(m["path"]))==m["sha256"] for members in manifest.values() for m in members)


if __name__ == "__main__":
    main()
