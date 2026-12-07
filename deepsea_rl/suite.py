"""Testreihe (T24, I39): eine Verbesserung muss über viele Umgebungen helfen, nicht nur auf Deep Sea.

Rechnet jede Einstellung auf allen Umgebungen der Testreihe, normiert die Returns je Umgebung auf
[untere Referenz = 0, obere Referenz = 1] und fasst sie zusammen:

- je Umgebung: normierter Return ohne Zufall am Ende (Mittel ± Std. über Seeds)
- Gesamtwert: IQM (Mittel der mittleren 50 %) über alle Läufe aller Umgebungen, mit 95-%-Intervall
  aus einem nach Umgebungen geschichteten Bootstrap (wie in rliable). Umgebungen mit
  ``Reference.in_total=False`` (Glukose, T44) zählen nur für „schadet nirgends“, nicht im Gesamtwert;
  --alle-im-gesamtwert nimmt sie wieder auf (so wurden die Berichte bis T43 gerechnet).
- „schadet nirgends“: in welchen Umgebungen eine Einstellung um mehr als --harm (normiert) unter der
  Basis liegt und ein einseitiger Mann-Whitney-Test das mit p < --alpha stützt. Liegt sie nur im
  Mittel darunter, ohne dass der Test es stützt, steht die Umgebung unter „Verdacht“.

Seeds: standardmäßig 5 je Umgebung, bei Umgebungen mit großer Streuung mehr (SEEDS_PER_ENV).

Eine Einstellung ist eine Variante aus agents.py, optional mit festen Werten aus AgentConfig:

    ens_switch_prior
    ens_switch_prior:target_bonus=0.1,target_bonus_clip=0.1

Fertige Läufe werden übersprungen. Neue Einstellungen in denselben Ordner rechnen, dann wird die
Ausgangslage wiederverwendet.

Beispiele:
    python suite.py                                   # Ausgangslage: 5 Varianten, 6 Umgebungen, 5 Seeds
    python suite.py --budget smoke --seeds 0          # nur prüfen, ob alles durchläuft (Seeds für alle gleich)
    python suite.py --setups "ens_switch_prior:beta=1.0" --basis ens_switch_prior --name summary_beta
    python suite.py --envs deepsea15 cartpole jaxtari-freeway
    python suite.py --report-only
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, trim_mean

from agents import VARIANTS, AgentConfig, make_config
from benchmark import _job, _parse_bool
from envs import ENVS, make_env

SUITE_ENVS = ["deepsea15", "mountaincar", "acrobot", "cartpole", "lunarlander", "glucose-adolescent1"]
BASELINE_SETUPS = ["dqn", "ens_eps", "ens_switch_prior", "ens_ucb_prior", "boot_prior"]

DEFAULT_SEEDS = 5
#: Mehr Seeds, wo die Läufe stark streuen (Ausgangslage 02.12.: mit 5 Seeds war DQN auf Glukose nur
#: durch Seed-Glück vorn).
SEEDS_PER_ENV = {"glucose-adolescent1": 10, "glucose-adult1": 10, "lunarlander": 10}

#: Budget "short" der Testreihe; Deep Sea 15x15 wie in den bisherigen Vergleichen mit 30.000 Schritten.
SHORT_STEPS = {
    "deepsea15": 30_000,
    "mountaincar": 50_000,
    "acrobot": 30_000,
    "cartpole": 20_000,
    "lunarlander": 50_000,
    "glucose-adolescent1": 20_000,
    "glucose-adult1": 20_000,
    "jaxtari-freeway": 50_000,
}


@dataclass(frozen=True)
class Reference:
    """Bezugswerte der Normierung: ``low`` wird 0, ``high`` wird 1.

    Ist ``fixed_action`` gesetzt, ist ``low`` der Return einer Strategie, die immer diese Aktion
    wählt (berechnet auf denselben Startzuständen wie die Bewertung der Agenten).
    Mit ``in_total=False`` zählt die Umgebung nur für „schadet nirgends“, nicht im Gesamtwert.
    """

    low: float | None
    high: float
    note: str
    fixed_action: int | None = None
    in_total: bool = True


REFERENCES = {
    "deepsea15": Reference(0.0, 1.0, "0 = Ziel nie erreicht, 1 = Ziel"),
    "deepsea10": Reference(0.0, 1.0, "0 = Ziel nie erreicht, 1 = Ziel"),
    "mountaincar": Reference(-200.0, -110.0, "nie oben / Gymnasium-Schwelle „gelöst“"),
    "acrobot": Reference(-500.0, -100.0, "nie oben / Gymnasium-Schwelle „gelöst“"),
    "cartpole": Reference(20.0, 475.0, "etwa Zufall / Gymnasium-Schwelle „gelöst“"),
    "lunarlander": Reference(-200.0, 200.0, "etwa Zufall / Gymnasium-Schwelle „gelöst“"),
    # Glukose nur für „schadet“ (T44): der Endwert aus 3 Bewertungsepisoden ist vor allem Rauschen
    "glucose-adolescent1": Reference(None, 480.0, "feste Grundrate (1.0×) / jeder Schritt ohne Risiko",
                                     fixed_action=2, in_total=False),
    "glucose-adult1": Reference(None, 480.0, "feste Grundrate (1.0×) / jeder Schritt ohne Risiko", fixed_action=2,
                                in_total=False),
    # JAXtari: Bezugswerte aus jaxtari_pruefen.py (05.12., Ersatz-Sprites, 2.000 Schritte je Episode)
    "jaxtari-freeway": Reference(0.0, 21.0, "Zufall, nie drüben / immer nur hoch (21 Überquerungen)"),
    "jaxtari-pong": Reference(-21.0, 21.0, "jeden Punkt verloren / jeden Punkt gewonnen (Zufall −19.4)"),
    "jaxtari-breakout": Reference(0.0, 30.0, "kein Stein / 30 Steine im ersten Leben (grob)"),
}


# ---------------------------------------------------------------- Einstellungen
@dataclass(frozen=True)
class Setup:
    """Eine Variante plus feste Werte aus AgentConfig, z. B. ``ens_switch_prior:beta=1.0``."""

    name: str
    variant: str
    overrides: tuple[tuple[str, object], ...] = ()

    @property
    def folder(self) -> str:
        """Ordnername ohne Sonderzeichen."""
        return self.name.replace(":", "__").replace(",", "_").replace("=", "-").replace("/", "+")


def parse_setup(text: str) -> Setup:
    """Liest ``variante`` oder ``variante:feld=wert,feld=wert``; Werte im Typ des AgentConfig-Felds."""
    variant, _, rest = text.partition(":")
    if variant not in VARIANTS:
        msg = f"Unbekannte Variante {variant!r}. Erlaubt: {', '.join(VARIANTS)}"
        raise ValueError(msg)
    types = {f.name: type(f.default) for f in fields(AgentConfig)}
    overrides = []
    for item in filter(None, rest.split(",")):
        key, sep, value = item.partition("=")
        if not sep or key not in types or key == "total_steps":
            msg = f"{item!r} ist keine Einstellung der Form feld=wert mit einem Feld aus AgentConfig."
            raise ValueError(msg)
        overrides.append((key, _parse_bool(value) if types[key] is bool else types[key](value)))
    return Setup(text, variant, tuple(overrides))


def seeds_for(env: str, seeds: list[int] | None) -> list[int]:
    """Seeds einer Umgebung: die angegebenen, sonst 0 bis SEEDS_PER_ENV (Standard DEFAULT_SEEDS) - 1."""
    return list(seeds) if seeds is not None else list(range(SEEDS_PER_ENV.get(env, DEFAULT_SEEDS)))


def steps_for(env: str, budget: str) -> int:
    """Umgebungsschritte je Lauf: bei "short" die Werte der Testreihe, sonst das Budget der Umgebung."""
    if budget == "short" and env in SHORT_STEPS:
        return SHORT_STEPS[env]
    return ENVS[env].budgets[budget]


# ---------------------------------------------------------------- Normierung
def fixed_policy_return(env_name: str, action: int) -> float:
    """Return einer Strategie, die immer ``action`` wählt, auf den Bewertungs-Startzuständen der Agenten."""
    env, episodes = make_env(env_name), make_config(env_name).eval_episodes
    returns = []
    for i in range(episodes):
        env.reset(10_000 + i)  # wie UncertaintyDQN.evaluate
        total = 0.0
        for _ in range(env.max_episode_steps):
            _, r, term, trunc = env.step(action)
            total += r
            if term or trunc:
                break
        returns.append(total)
    return float(np.mean(returns))


def references(envs: list[str], out: Path) -> dict[str, tuple[float, float]]:
    """(low, high) je Umgebung; feste Strategien werden einmal gerechnet und in out/referenzen.json gespeichert."""
    cache_path = out / "referenzen.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    refs = {}
    for env in envs:
        ref = REFERENCES.get(env)
        if ref is None:
            msg = f"Für {env!r} gibt es keine Bezugswerte; bitte in REFERENCES ergänzen."
            raise KeyError(msg)
        low = ref.low
        if low is None:
            if env not in cache:
                print(f"Referenz für {env}: feste Aktion {ref.fixed_action} wird gerechnet ...", flush=True)
                cache[env] = fixed_policy_return(env, ref.fixed_action)
                out.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, indent=2))
            low = cache[env]
        if ref.high <= low:
            msg = f"Obere Referenz von {env} ({ref.high}) liegt nicht über der unteren ({low})."
            raise ValueError(msg)
        refs[env] = (low, ref.high)
    return refs


def normalize(value: float | np.ndarray, ref: tuple[float, float]) -> float | np.ndarray:
    """(value - low) / (high - low)."""
    low, high = ref
    return (value - low) / (high - low)


# ---------------------------------------------------------------- Zusammenfassen
def iqm(x: np.ndarray) -> float:
    """Interquartilsmittel: Mittel der mittleren 50 %."""
    return float(trim_mean(np.asarray(x, dtype=float), 0.25))


def iqm_interval(per_env: list[np.ndarray], reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95-%-Intervall des IQM, Seeds werden je Umgebung mit Zurücklegen gezogen."""
    rng = np.random.default_rng(seed)
    draws = [iqm(np.concatenate([rng.choice(s, len(s)) for s in per_env])) for _ in range(reps)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def iqm_diff_interval(a: list[np.ndarray], b: list[np.ndarray], reps: int = 2000,
                      seed: int = 0) -> tuple[float, float, float]:
    """IQM(a) - IQM(b) mit 95-%-Intervall; Seeds je Umgebung und Einstellung mit Zurücklegen gezogen."""
    rng = np.random.default_rng(seed)
    draws = [iqm(np.concatenate([rng.choice(s, len(s)) for s in a]))
             - iqm(np.concatenate([rng.choice(s, len(s)) for s in b])) for _ in range(reps)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return iqm(np.concatenate(a)) - iqm(np.concatenate(b)), float(lo), float(hi)


def collect(out: Path, setups: list[Setup], envs: list[str], seeds: list[int] | None) -> dict:
    """Rohwerte je Einstellung und Umgebung: Return am Ende und Mittel der Kurve, je Seed."""
    data: dict[str, dict[str, dict[str, list[float]]]] = {}
    for st in setups:
        for env in envs:
            ends, curves = [], []
            for s in seeds_for(env, seeds):
                path = out / st.folder / env / f"{st.variant}_seed{s}.json"
                if path.exists():
                    r = json.loads(path.read_text())
                    ends.append(r["eval_returns"][-1])
                    curves.append(float(np.mean(r["eval_returns"])))
            if ends:
                data.setdefault(st.name, {})[env] = {"end": ends, "curve": curves}
    return data


def compare(values: list[float], basis: list[float], ref: tuple[float, float], harm: float,
            alpha: float) -> tuple[float, float, float, str]:
    """Normierter Abstand der Mittelwerte zur Basis, einseitige p-Werte und Urteil.

    Urteil: "schadet" (Abstand < -harm und Mann-Whitney ``less`` mit p < alpha), "verdacht" (nur der
    Abstand), "besser" (Abstand > harm und ``greater`` mit p < alpha) oder "".
    """
    diff = float(normalize(np.mean(values), ref) - normalize(np.mean(basis), ref))
    if np.ptp(np.concatenate([values, basis])) == 0:  # alle gleich: kein Unterschied
        return diff, 1.0, 1.0, ""
    p_less = float(mannwhitneyu(values, basis, alternative="less").pvalue)
    p_greater = float(mannwhitneyu(values, basis, alternative="greater").pvalue)
    if diff < -harm:
        return diff, p_less, p_greater, "schadet" if p_less < alpha else "verdacht"
    if diff > harm and p_greater < alpha:
        return diff, p_less, p_greater, "besser"
    return diff, p_less, p_greater, ""


def report(data: dict, refs: dict[str, tuple[float, float]], setups: list[Setup], basis: Setup,
           harm: float, alpha: float = 0.05, all_in_total: bool = False) -> tuple[str, dict]:
    """Text für die Konsole und dieselben Zahlen als dict (für summary.json)."""
    names = [st.name for st in setups if st.name in data]
    envs = [e for e in refs if all(e in data.get(n, {}) for n in names)]
    total_envs = [e for e in envs if all_in_total or REFERENCES[e].in_total]
    missing = sorted({e for n in names for e in data[n]} - set(envs))
    width = max([len(n) for n in names] + [12])
    lines, numbers = [], {"envs": envs, "total_envs": total_envs, "references": {e: refs[e] for e in envs},
                          "setups": {}}

    lines.append("Normierter Return ohne Zufall am Ende (0 = untere, 1 = obere Referenz), Mittel ± Std. über Seeds")
    lines.append(f"{'Einstellung':<{width}} " + " ".join(f"{e[:14]:>15}" for e in envs))
    for n in names:
        cells = []
        for e in envs:
            v = normalize(np.array(data[n][e]["end"]), refs[e])
            cells.append(f"{v.mean():>7.2f} ± {v.std():<5.2f}")
        lines.append(f"{n:<{width}} " + " ".join(cells))

    only_harm = [e for e in envs if e not in total_envs]
    lines += ["", "Gesamtwert (IQM über alle Läufe, 95-%-Intervall aus geschichtetem Bootstrap)"
                  + (f"; ohne {', '.join(only_harm)} (nur für „schadet“)" if only_harm else ""),
              f"{'Einstellung':<{width}} {'IQM Ende':>9} {'Intervall':>16} {'IQM Kurve':>10} {'Läufe':>6}"]
    for n in names:
        ends = [normalize(np.array(data[n][e]["end"]), refs[e]) for e in total_envs]
        curves = [normalize(np.array(data[n][e]["curve"]), refs[e]) for e in total_envs]
        if total_envs:
            lo, hi = iqm_interval(ends)
            total_end, total_curve = iqm(np.concatenate(ends)), iqm(np.concatenate(curves))
        else:
            lo = hi = total_end = total_curve = float("nan")
        runs = sum(len(x) for x in ends)
        lines.append(f"{n:<{width}} {total_end:>9.2f} {f'[{lo:.2f}, {hi:.2f}]':>16} {total_curve:>10.2f} {runs:>6}")
        numbers["setups"][n] = {
            "iqm_end": total_end, "iqm_end_interval": [lo, hi], "iqm_curve": total_curve,
            "per_env": {e: {"end": data[n][e]["end"], "curve": data[n][e]["curve"]} for e in envs},
        }

    if basis.name in data:
        lines += ["", f"Schadet nirgends? Vergleich mit der Basis {basis.name}: schadet = normierter Mittelwert "
                      f"mehr als {harm} darunter und Mann-Whitney (einseitig) p < {alpha}; "
                      f"Verdacht = nur der Abstand; dahinter IQM-Differenz zur Basis mit 95-%-Intervall"]
        basis_ends = [normalize(np.array(data[basis.name][e]["end"]), refs[e]) for e in total_envs]
        for n in names:
            if n == basis.name:
                continue
            res = {e: compare(data[n][e]["end"], data[basis.name][e]["end"], refs[e], harm, alpha) for e in envs}
            harms = [e for e in envs if res[e][3] == "schadet"]
            suspect = [e for e in envs if res[e][3] == "verdacht"]
            better = [e for e in envs if res[e][3] == "besser"]
            verdict = "ja" if not harms else "nein: " + ", ".join(
                f"{e} {res[e][0]:+.2f} (p = {res[e][1]:.3f})" for e in harms)
            if suspect:
                verdict += "; Verdacht: " + ", ".join(f"{e} {res[e][0]:+.2f} (p = {res[e][1]:.2f})" for e in suspect)
            ends = [normalize(np.array(data[n][e]["end"]), refs[e]) for e in total_envs]
            d, dlo, dhi = iqm_diff_interval(ends, basis_ends) if total_envs else (float("nan"),) * 3
            lines.append(f"{n:<{width}} {verdict}   (gesichert besser in {len(better)} von {len(envs)}; "
                         f"IQM {d:+.2f} [{dlo:+.2f}, {dhi:+.2f}])")
            numbers["setups"][n]["vs_basis"] = {
                "basis": basis.name, "harm": harm, "alpha": alpha,
                "diff": {e: res[e][0] for e in envs},
                "p_less": {e: res[e][1] for e in envs},
                "p_greater": {e: res[e][2] for e in envs},
                "harms": harms, "suspect": suspect, "better": better,
                "iqm_diff": d, "iqm_diff_interval": [dlo, dhi],
            }

    lines += ["", "Referenzen (unten / oben):"]
    lines += [f"  {e:<20} {refs[e][0]:>9.1f} / {refs[e][1]:<7.1f} {REFERENCES[e].note}" for e in envs]
    if missing:
        lines += ["", f"Nicht im Gesamtwert, weil nicht für alle Einstellungen gerechnet: {', '.join(missing)}"]
    return "\n".join(lines), numbers


# ---------------------------------------------------------------- Ablauf
def available(envs: list[str]) -> list[str]:
    """Umgebungen, die sich bauen lassen; fehlende Pakete oder Sprites werden gemeldet und übersprungen."""
    ok = []
    for env in envs:
        try:
            make_env(env)
        except Exception as err:  # noqa: BLE001  (jede Ursache führt zum Überspringen)
            print(f"übersprungen: {env} ({type(err).__name__}: {err})")
        else:
            ok.append(env)
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setups", nargs="+", default=BASELINE_SETUPS, help="Varianten, optional mit :feld=wert,...")
    p.add_argument("--basis", default=None, help="Vergleich für „schadet nirgends“ (Standard: erste Einstellung)")
    p.add_argument("--envs", nargs="+", default=SUITE_ENVS, choices=list(ENVS))
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help=f"für alle Umgebungen gleich (Standard: {DEFAULT_SEEDS}, mehr laut SEEDS_PER_ENV)")
    p.add_argument("--budget", choices=["smoke", "short", "long"], default="short")
    p.add_argument("--harm", type=float, default=0.1, help="ab diesem normierten Abstand gilt es als Schaden")
    p.add_argument("--alpha", type=float, default=0.05, help="Signifikanzniveau des Mann-Whitney-Tests")
    p.add_argument("--out", type=Path, default=None, help="Standard: results/suite/<budget>")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--name", default="summary", help="Dateiname des Berichts ohne Endung (Standard: summary)")
    p.add_argument("--alle-im-gesamtwert", action="store_true",
                   help="auch Umgebungen mit in_total=False (Glukose) in den Gesamtwert nehmen, wie bis T43")
    args = p.parse_args()

    setups = [parse_setup(t) for t in args.setups]
    basis = parse_setup(args.basis) if args.basis else setups[0]
    if basis.name not in {st.name for st in setups}:
        setups.append(basis)
    out = args.out or Path("results/suite") / args.budget
    envs = args.envs if args.report_only else available(args.envs)

    if not args.report_only:
        jobs = []
        for st in setups:
            for env in envs:
                (out / st.folder / env).mkdir(parents=True, exist_ok=True)
                cfg = make_config(env, steps_for(env, args.budget), args.budget, **dict(st.overrides))
                for s in seeds_for(env, args.seeds):
                    path = out / st.folder / env / f"{st.variant}_seed{s}.json"
                    if not path.exists():
                        jobs.append((env, st.variant, s, cfg, str(path)))
        jobs.sort(key=lambda j: -j[3].total_steps)  # lange Läufe zuerst, damit am Ende keiner allein läuft
        print(f"{len(jobs)} Läufe offen -> {out}")
        start = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(_job, j) for j in jobs]
            for i, f in enumerate(as_completed(futures), 1):
                path = Path(f.result())
                print(f"  [{i}/{len(jobs)}] {path.parent.parent.name}/{path.parent.name}/{path.stem}"
                      f"  ({time.perf_counter() - start:.0f}s)", flush=True)

    data = collect(out, setups, envs, args.seeds)
    if not data:
        print("Keine Ergebnisse gefunden.")
        return
    refs = references([e for e in envs if any(e in d for d in data.values())], out)
    text, numbers = report(data, refs, setups, basis, args.harm, args.alpha, args.alle_im_gesamtwert)
    print("\n" + text)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.txt").write_text(text + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(numbers, indent=2))
    print(f"\nGespeichert: {out / f'{args.name}.txt'}\n             {out / f'{args.name}.json'}")


if __name__ == "__main__":
    main()
