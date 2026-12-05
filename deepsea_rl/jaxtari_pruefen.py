"""JAXtari vorbereiten: prüft die Sprites, misst Tempo und Bezugswerte je Spiel.

JAXtari sind Atari-Spiele in JAX mit objektbasierten Beobachtungen (Positionen, Größen statt Pixel). Unser
Agent bleibt torch: ``envs.JaxtariEnv`` wandelt die JAX-Arrays in NumPy um, deshalb braucht ``probly_rl``
keine JAX-Fassung.

Vorher einmalig die Sprites installieren (fragt nach dem Besitz einer Lizenz für die Original-ROMs; wer
keine hat, antwortet N und bekommt Ersatz-Sprites):

    python -m jaxtari.install_sprites

Dann:

    python jaxtari_pruefen.py                        # Freeway, Pong, Breakout
    python jaxtari_pruefen.py --spiele freeway --episoden 3

Ausgabe: ``results/jaxtari/pruefung.txt`` und ``.json``. Je Spiel: Größe der Beobachtung, Zahl der Aktionen,
Schritte je Sekunde, Return und Länge einer Zufallsstrategie und jeder festen Aktion. Daraus werden die
Bezugswerte für ``suite.py`` (``REFERENCES``) gesetzt.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

OUT = Path("results/jaxtari")


def sprites_ok() -> bool:
    import jaxtari

    return jaxtari.read_installed_sprite_version() is not None


def play(env, policy, seed: int, rng: np.random.Generator) -> tuple[float, int]:  # noqa: ANN001
    env.reset(seed)
    total, steps = 0.0, 0
    for _ in range(env.max_episode_steps):
        _, r, term, trunc = env.step(policy(rng))
        total += r
        steps += 1
        if term or trunc:
            break
    return total, steps


def check(game: str, episodes: int) -> dict:
    from envs import make_env

    start = time.perf_counter()
    env = make_env(f"jaxtari-{game}")
    build = time.perf_counter() - start
    rng = np.random.default_rng(0)
    n = env.n_actions

    env.reset(0)
    start = time.perf_counter()
    for _ in range(2000):
        _, _, term, trunc = env.step(int(rng.integers(n)))
        if term or trunc:
            env.reset(1)
    speed = 2000 / (time.perf_counter() - start)

    def summary(policy) -> dict:  # noqa: ANN001
        runs = [play(env, policy, 10_000 + i, rng) for i in range(episodes)]
        returns, lengths = zip(*runs, strict=True)
        return {"return_mean": float(np.mean(returns)), "return_min": float(np.min(returns)),
                "return_max": float(np.max(returns)), "length_mean": float(np.mean(lengths))}

    result = {"game": game, "obs_dim": env.obs_dim, "n_actions": n, "max_episode_steps": env.max_episode_steps,
              "build_seconds": build, "steps_per_second": speed,
              "random": summary(lambda g: int(g.integers(n))),
              "fixed": {a: summary(lambda g, a=a: a) for a in range(n)}}
    return result


def text(results: list[dict]) -> str:
    lines = ["JAXtari: Prüfung je Spiel (Bewertung wie in der Testreihe: Startzustände 10000 ff.)", ""]
    for r in results:
        lines.append(f"{r['game']}: Beobachtung {r['obs_dim']} Werte, {r['n_actions']} Aktionen, "
                     f"höchstens {r['max_episode_steps']} Schritte je Episode")
        lines.append(f"  Tempo {r['steps_per_second']:.0f} Schritte/s (Aufbau mit JIT {r['build_seconds']:.0f} s); "
                     f"50.000 Schritte Umgebung allein etwa {50_000 / r['steps_per_second'] / 60:.1f} min")
        rnd = r["random"]
        lines.append(f"  Zufall:       Return {rnd['return_mean']:7.1f} ({rnd['return_min']:.0f} bis {rnd['return_max']:.0f}), "
                     f"Länge {rnd['length_mean']:.0f}")
        for a, f in r["fixed"].items():
            lines.append(f"  feste Aktion {a}: Return {f['return_mean']:7.1f}, Länge {f['length_mean']:.0f}")
        best_fixed = max(r["fixed"].values(), key=lambda f: f["return_mean"])["return_mean"]
        lines.append(f"  Vorschlag untere Referenz: max(Zufall, beste feste Aktion) = "
                     f"{max(rnd['return_mean'], best_fixed):.1f}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spiele", nargs="+", default=["freeway", "pong", "breakout"])
    p.add_argument("--episoden", type=int, default=5, help="Episoden je Strategie")
    args = p.parse_args()
    if not sprites_ok():
        print("Die JAXtari-Sprites fehlen. Einmalig installieren (fragt nach einer Lizenz für die Original-ROMs;\n"
              "ohne Lizenz mit N antworten, dann kommen Ersatz-Sprites):\n\n    python -m jaxtari.install_sprites\n")
        raise SystemExit(1)
    results = []
    for game in args.spiele:
        print(f"{game} ...", flush=True)
        results.append(check(game, args.episoden))
    report = text(results)
    print("\n" + report)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pruefung.txt").write_text(report + "\n")
    (OUT / "pruefung.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
