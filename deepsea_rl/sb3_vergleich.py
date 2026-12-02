"""probly mit Algorithmen aus stable-baselines3: PPO mit Weltmodell-Bonus, SAC mit Optimistic Actor-Critic.

Je Paar dieselben Einstellungen, nur der probly-Teil kommt dazu:

    ppo        gegen  ppo_bonus   (diskret: Deep Sea 10x10, MountainCar)
    sac        gegen  oac         (stufenlos: MountainCarContinuous, Pendulum)

Jeder Lauf wird als JSON gespeichert (wie benchmark.py), fertige Läufe werden übersprungen.

Beispiele:
    python sb3_vergleich.py                         # alles, Seeds 0 bis 4
    python sb3_vergleich.py --runs ppo ppo_bonus --envs deepsea10 --seeds 0 1
    python sb3_vergleich.py --report-only
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

#: Umgebung -> (Algorithmen, Schritte, Schwelle für „gelöst“ oder None)
ENVS = {
    "deepsea10": (("ppo", "ppo_bonus"), 30_000, 0.5),
    "mountaincar": (("ppo", "ppo_bonus"), 100_000, -110.0),
    "mountaincar_cont": (("sac", "oac"), 50_000, 90.0),
    "pendulum": (("sac", "oac"), 20_000, None),
}
EVAL_POINTS, EVAL_EPISODES = 10, 3


def make(env_name: str):  # noqa: ANN201
    import gymnasium as gym

    from envs import make_env
    from probly_rl.sb3 import to_gym

    if env_name == "deepsea10":
        return to_gym(make_env("deepsea10"))
    ids = {"mountaincar": "MountainCar-v0", "mountaincar_cont": "MountainCarContinuous-v0", "pendulum": "Pendulum-v1"}
    return gym.make(ids[env_name])


def evaluate(model, env_name: str) -> float:  # noqa: ANN001
    env = make(env_name)
    returns = []
    for i in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=10_000 + i)
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            total += float(r)
            done = term or trunc
        returns.append(total)
    return float(np.mean(returns))


def run(env_name: str, algo: str, seed: int, path: str) -> str:
    import torch
    from stable_baselines3 import PPO, SAC

    from probly_rl.sb3 import OptimisticSAC, WorldModelBonus

    torch.set_num_threads(1)
    steps = ENVS[env_name][1]
    env = make(env_name)
    if algo == "ppo_bonus":
        env = WorldModelBonus(env, beta=0.05, warmup=1_000, decay_steps=steps // 2, seed=seed)
    if algo.startswith("ppo"):
        model = PPO("MlpPolicy", env, seed=seed, verbose=0)
    else:
        cls = OptimisticSAC if algo == "oac" else SAC
        model = cls("MlpPolicy", env, seed=seed, verbose=0, learning_starts=1_000)
    result = {"env": env_name, "variant": algo, "seed": seed, "total_steps": steps,
              "eval_steps": [], "eval_returns": [], "seconds": 0.0}
    start = time.perf_counter()
    chunk = steps // EVAL_POINTS
    for i in range(1, EVAL_POINTS + 1):
        model.learn(chunk, reset_num_timesteps=False)
        result["eval_steps"].append(i * chunk)
        result["eval_returns"].append(evaluate(model, env_name))
    result["seconds"] = time.perf_counter() - start
    Path(path).write_text(json.dumps(result))
    return path


def report(out: Path, envs: list[str], seeds: list[int]) -> str:
    lines = ["Return ohne Zufall am Ende (Mittel ± Std.), gelöst, Mittel über die Kurve, Mann-Whitney gegen die Basis",
             ""]
    for env in envs:
        algos, _, solved_at = ENVS[env]
        lines.append(env)
        base = None
        for algo in algos:
            rs = [json.loads(p.read_text()) for s in seeds if (p := out / env / f"{algo}_seed{s}.json").exists()]
            if not rs:
                continue
            end = np.array([r["eval_returns"][-1] for r in rs])
            curve = np.mean([np.mean(r["eval_returns"]) for r in rs])
            solved = f"{(end > solved_at).sum()}/{len(rs)}" if solved_at is not None else "–"
            p = ""
            if base is None:
                base = end
            elif np.ptp(np.concatenate([end, base])) > 0:
                p = f"p = {mannwhitneyu(end, base, alternative='two-sided').pvalue:.2f}"
            secs = np.mean([r["seconds"] for r in rs])
            lines.append(f"  {algo:10} {end.mean():9.1f} ± {end.std():<7.1f} gelöst {solved:>5}  Kurve {curve:9.1f}"
                         f"  {secs:5.0f} s  {p}  je Seed: {np.round(end, 1).tolist()}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="+", default=list(ENVS), choices=list(ENVS))
    p.add_argument("--runs", nargs="+", default=None, help="nur diese Algorithmen")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--out", type=Path, default=Path("results/sb3"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if not args.report_only:
        jobs = []
        for env in args.envs:
            (args.out / env).mkdir(parents=True, exist_ok=True)
            for algo in ENVS[env][0]:
                if args.runs and algo not in args.runs:
                    continue
                for s in args.seeds:
                    path = args.out / env / f"{algo}_seed{s}.json"
                    if not path.exists():
                        jobs.append((env, algo, s, str(path)))
        jobs.sort(key=lambda j: -ENVS[j[0]][1])
        print(f"{len(jobs)} Läufe offen -> {args.out}")
        start = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run, *j) for j in jobs]
            for i, f in enumerate(as_completed(futures), 1):
                print(f"  [{i}/{len(jobs)}] {Path(f.result()).parent.name}/{Path(f.result()).stem}"
                      f"  ({time.perf_counter() - start:.0f}s)", flush=True)
    text = report(args.out, args.envs, args.seeds)
    print("\n" + text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
