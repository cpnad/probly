"""T16: Gleiches Tuning für DQN, Basis und Standard. Zufallssuche, über mehrere Nächte fortsetzbar.

Jede Variante bekommt dieselben Versuche: Versuch i zieht seine Werte immer gleich (Zufallsgenerator mit
Seed 1000 + i), jede Variante nutzt davon die Einstellungen, die sie hat. Versuch 0 sind die
Voreinstellungen. Gerechnet wird auf der Testreihe ohne Glukose (Deep Sea 15×15, MountainCar, Acrobot,
CartPole, LunarLander) mit den Seeds 100 bis 102, also getrennt von den Seeds der Auswertung (0 bis 59).

Jeder Lauf wird über ``suite.py`` als JSON gespeichert (``results/tuning``), fertige Läufe werden
übersprungen. Abbrechen ist jederzeit möglich; derselbe Befehl macht weiter. Mit ``--bis`` beginnt das
Skript keinen neuen Block mehr, wenn er voraussichtlich nicht vor dieser Uhrzeit fertig wird.

    python tuning.py --versuche 30 --bis 10:30      # rechnen
    python tuning.py --bericht                       # Rangliste je Variante -> results/tuning/summary_t16.txt
    python tuning.py --bestaetigen                   # Beste je Variante auf den Seeds 0 bis 39 der Testreihe
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from suite import collect, iqm, normalize, parse_setup, references

OUT = Path("results/tuning")
ENVS = ["deepsea15", "mountaincar", "acrobot", "cartpole", "lunarlander"]
SEEDS = [100, 101, 102]
BASES = {
    "dqn": "dqn",
    "basis": "ens_switch_prior",
    "standard": "ens_switch_prior:dueling=1,per_alpha=0.6,per_sigma=0.0,directed=thompson_ucb,eps_repeat_mu=2.0",
}
#: Ordnernamen der ungetunten Einstellungen in der Testreihe (results/suite/short)
UNTUNED = ["dqn", "ens_switch_prior",
           "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"]
COMMON = ("lr", "batch_size", "target_update_steps", "eps_decay_frac")  # gelten für alle drei
ENSEMBLE = ("switch_frac", "beta", "prior_scale")  # nur Ensemble mit UCB und Prior


def draw(trial: int) -> dict[str, float | int]:
    """Werte von Versuch ``trial``; Versuch 0 = Voreinstellungen (leer)."""
    if trial == 0:
        return {}
    rng = np.random.default_rng(1000 + trial)
    frac = float(rng.choice([0.1, 0.2, 0.3, 0.5]))
    return {
        "lr": float(f"{10 ** rng.uniform(-4.0, -2.7):.2e}"),  # 1e-4 bis 2e-3
        "batch_size": int(rng.choice([32, 64, 128])),
        "target_update_steps": int(rng.choice([250, 500, 1000])),
        "eps_decay_frac": frac,
        "switch_frac": frac,  # in der Voreinstellung gleich (0.3): Wechsel zu UCB, wenn ε unten ist
        "beta": float(rng.choice([0.5, 1.0, 2.0, 4.0])),
        "prior_scale": float(rng.choice([1.0, 3.0, 10.0])),
    }


def setup(variant: str, trial: int) -> str:
    """Einstellung für ``suite.py``, z. B. ``dqn:lr=0.0003,batch_size=64,...``."""
    base = BASES[variant]
    keys = COMMON if variant == "dqn" else COMMON + ENSEMBLE
    items = [f"{k}={v}" for k, v in draw(trial).items() if k in keys]
    if not items:
        return base
    return base + ("," if ":" in base else ":") + ",".join(items)


def run_block(trials: list[int], budget: str) -> None:
    setups = [setup(v, t) for t in trials for v in BASES]
    cmd = [sys.executable, "suite.py", "--out", str(OUT), "--budget", budget, "--envs", *ENVS,
           "--seeds", *map(str, SEEDS), "--name", "tuning_lauf", "--basis", setups[0], "--setups", *setups]
    subprocess.run(cmd, check=True)


def done(trial: int) -> bool:
    return all((OUT / parse_setup(setup(v, trial)).folder / env / f"{parse_setup(setup(v, trial)).variant}_seed{s}.json")
               .exists() for v in BASES for env in ENVS for s in SEEDS)


def scores() -> dict[str, list[tuple[float, int]]]:
    """IQM des normierten Returns am Ende je Variante und Versuch (nur vollständige Versuche)."""
    refs = references(ENVS, Path("results/suite/short"))
    out: dict[str, list[tuple[float, int]]] = {v: [] for v in BASES}
    trial = 0
    while True:
        if not any((OUT / parse_setup(setup(v, trial)).folder).exists() for v in BASES):
            break
        for v in BASES:
            st = parse_setup(setup(v, trial))
            data = collect(OUT, [st], ENVS, SEEDS).get(st.name, {})
            if len(data) == len(ENVS) and all(len(d["end"]) == len(SEEDS) for d in data.values()):
                values = np.concatenate([normalize(np.array(data[e]["end"]), refs[e]) for e in ENVS])
                out[v].append((iqm(values), trial))
        trial += 1
    return out


def report() -> str:
    lines = ["T16: Zufallssuche, IQM des normierten Returns am Ende über 5 Umgebungen × 3 Seeds (100 bis 102).",
             "Versuch 0 = Voreinstellungen. Beste fünf je Variante:", ""]
    for v, rows in scores().items():
        rows.sort(reverse=True)
        default = next((s for s, t in rows if t == 0), float("nan"))
        lines.append(f"{v} ({len(rows)} Versuche fertig, Voreinstellung {default:.2f})")
        for s, t in rows[:5]:
            lines.append(f"  {s:5.2f}  Versuch {t:>2}  {setup(v, t)}")
        lines.append("")
    return "\n".join(lines)


def confirm(seeds: list[int]) -> None:
    """Rechnet den besten Versuch je Variante auf der Testreihe (Seeds der Auswertung) neben den ungetunten."""
    best = {}
    for v, rows in scores().items():
        rows.sort(reverse=True)
        best[v] = rows[0][1]
    tuned = [setup(v, t) for v, t in best.items() if t != 0]
    print("Bestätigung T16, beste Versuche: " + ", ".join(f"{v} {t}" for v, t in best.items()), flush=True)
    cmd = [sys.executable, "suite.py", "--seeds", *map(str, seeds), "--basis", "ens_switch_prior",
           "--name", "summary_t16_bestaetigung", "--setups", *UNTUNED, *tuned]
    subprocess.run(cmd, check=True)


def main() -> None:
    global OUT  # noqa: PLW0603
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--versuche", type=int, default=30, help="Versuche 0 bis N-1 je Variante")
    p.add_argument("--block", type=int, default=3, help="Versuche, die zusammen gerechnet werden")
    p.add_argument("--bis", default=None, help="Uhrzeit HH:MM, ab der kein neuer Block mehr beginnt")
    p.add_argument("--bericht", action="store_true")
    p.add_argument("--bestaetigen", action="store_true", help="Beste je Variante auf der Testreihe nachrechnen")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(40)), help="für --bestaetigen")
    p.add_argument("--out", type=Path, default=OUT, help="nur zum Testen ändern")
    p.add_argument("--budget", default="short", help="nur zum Testen ändern (smoke)")
    args = p.parse_args()
    OUT = args.out
    if args.bestaetigen:
        confirm(args.seeds)
        return

    if not args.bericht:
        deadline = None
        if args.bis:
            h, m = map(int, args.bis.split(":"))
            now = dt.datetime.now()
            deadline = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if deadline <= now:
                deadline += dt.timedelta(days=1)
        todo = [t for t in range(args.versuche) if not done(t)]
        estimate = 40 * 60.0  # Sekunden je Block, bis der erste gemessen ist
        for i in range(0, len(todo), args.block):
            block = todo[i:i + args.block]
            if deadline and dt.datetime.now() + dt.timedelta(seconds=estimate) > deadline:
                print(f"Halt vor Block {block}: voraussichtlich nicht vor {args.bis} fertig. Weiter mit demselben Befehl.")
                break
            start = time.perf_counter()
            print(f"Block {block} startet {dt.datetime.now():%H:%M}", flush=True)
            run_block(block, args.budget)
            estimate = time.perf_counter() - start
    text = report()
    print(text)
    (OUT / "summary_t16.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
