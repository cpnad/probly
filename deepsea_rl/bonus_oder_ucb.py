"""T7: Unsicherheit in der Aktionswahl (UCB) oder als Bonus auf die Belohnung? Vergleich auf Deep Sea.

Derselbe DQN aus ``probly_rl``, nur die Stelle, an der die probly-Unsicherheit wirkt, ändert sich:

    dqn                  ε-greedy, ein Netz, keine Unsicherheit
    dqn_bonus            dqn + Weltmodell-Bonus (``WorldModelBonus``) auf die Belohnung
    ens_eps_prior        Ensemble + Prior, ε-greedy auf dem Mittel (Unsicherheit nicht genutzt)
    ens_eps_prior_bonus  ens_eps_prior + Weltmodell-Bonus
    ens_switch_prior     Ensemble + Prior, ε → UCB: Unsicherheit in der Aktionswahl (Basis der Testreihe)
    ens_switch_prior_bonus  beides

Der Bonus wirkt nur beim Lernen; bewertet wird auf der Umgebung ohne Wrapper. Einstellungen des
Bonus wie bei PPO in T33: β = 0.05, 1.000 Schritte Aufwärmen, Abfall auf 0 bis zur halben Laufzeit.

Jeder Lauf wird als JSON gespeichert, fertige Läufe werden übersprungen.

Beispiele:
    python bonus_oder_ucb.py --envs deepsea10 --seeds $(seq 0 19)
    python bonus_oder_ucb.py --report-only --envs deepsea10 deepsea15 --seeds $(seq 0 19)
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

VARIANTS = ("dqn", "dqn_bonus", "ens_eps_prior", "ens_eps_prior_bonus", "ens_switch_prior", "ens_switch_prior_bonus")
SOLVED = 0.5  # Deep Sea: Return 1 minus kleine Bewegungskosten, wenn das Ziel erreicht wird


def run(env_name: str, variant: str, seed: int, path: str) -> str:
    import torch

    from agents import VARIANTS as AGENTS
    from agents import make_config
    from envs import make_env
    from probly_rl import UncertaintyDQN
    from probly_rl.env import GymnasiumEnv
    from probly_rl.sb3 import WorldModelBonus, to_gym

    torch.set_num_threads(1)
    base = variant.removesuffix("_bonus")
    v = AGENTS[base]
    cfg = make_config(env_name)
    inner = make_env(env_name)
    env = inner
    if variant.endswith("_bonus"):
        wrapped = WorldModelBonus(to_gym(inner), beta=0.05, warmup=1_000, decay_steps=cfg.total_steps // 2, seed=seed)
        env = GymnasiumEnv(wrapped, max_episode_steps=inner.max_episode_steps)
    agent = UncertaintyDQN(env, eval_env=make_env(env_name), explore=v["explore"], config=cfg, seed=seed,
                           num_members=v.get("k"), prior_scale=cfg.prior_scale if v["prior"] else 0.0, name=variant)
    start = time.perf_counter()
    result = agent.learn()
    out = asdict(result) | {"env": env_name, "variant": variant, "seconds": time.perf_counter() - start}
    Path(path).write_text(json.dumps(out))
    return path


def first_solved(r: dict) -> float:
    """Schritte bis zur ersten Bewertung mit gelöstem Ziel (inf, wenn nie)."""
    hits = [s for s, ret in zip(r["eval_steps"], r["eval_returns"]) if ret > SOLVED]
    return float(hits[0]) if hits else float("inf")


def report(out: Path, envs: list[str], seeds: list[int]) -> str:
    lines = ["Gelöst am Ende (letzte Bewertung ohne Zufall), Fisher-Test gegen ens_switch_prior (zweiseitig),",
             "Median der Schritte bis zur ersten gelösten Bewertung, Mittel der Kurve", ""]
    for env in envs:
        lines.append(env)
        rows = {}
        for v in VARIANTS:
            rs = [json.loads(p.read_text()) for s in seeds if (p := out / env / f"{v}_seed{s}.json").exists()]
            if rs:
                rows[v] = rs
        ref = rows.get("ens_switch_prior")
        ref_solved = sum(r["eval_returns"][-1] > SOLVED for r in ref) if ref else None
        for v, rs in rows.items():
            solved = sum(r["eval_returns"][-1] > SOLVED for r in rs)
            p = ""
            if ref and v != "ens_switch_prior":
                table = [[solved, len(rs) - solved], [ref_solved, len(ref) - ref_solved]]
                p = f"p = {fisher_exact(table)[1]:.3f}"
            steps = np.median([first_solved(r) for r in rs])
            curve = np.mean([np.mean(r["eval_returns"]) for r in rs])
            secs = np.mean([r["seconds"] for r in rs])
            lines.append(f"  {v:24} {solved:>2}/{len(rs):<2}  erste Lösung {steps:>8.0f}  Kurve {curve:5.2f}"
                         f"  {secs:4.0f} s  {p}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", nargs="+", default=["deepsea10"], choices=["deepsea10", "deepsea15"])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--out", type=Path, default=Path("results/bonus_oder_ucb"))
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    if not args.report_only:
        jobs = []
        for env in args.envs:
            (args.out / env).mkdir(parents=True, exist_ok=True)
            for v in args.variants:
                for s in args.seeds:
                    path = args.out / env / f"{v}_seed{s}.json"
                    if not path.exists():
                        jobs.append((env, v, s, str(path)))
        print(f"{len(jobs)} Läufe offen -> {args.out}")
        start = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run, *j) for j in jobs]
            for i, f in enumerate(as_completed(futures), 1):
                path = Path(f.result())
                print(f"  [{i}/{len(jobs)}] {path.parent.name}/{path.stem}  ({time.perf_counter() - start:.0f}s)",
                      flush=True)

    text = report(args.out, args.envs, args.seeds)
    print("\n" + text)
    (args.out / "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
