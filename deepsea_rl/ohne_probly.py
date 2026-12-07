"""T54: Bringt probly wirklich etwas? Basis und Standard gegen die besten Verfahren ohne probly.

„Die besten ohne probly“ heißt hier: Einstellungen, die andere für genau diese Umgebung abgestimmt haben,
nicht wir. Dafür nehmen wir stable-baselines3 (SB3) mit den Hyperparametern aus dem rl-baselines3-zoo
(``hyperparams/dqn.yml`` und ``ppo.yml``, Stand 04.12.2026). Dazu kommt auf den beiden Umgebungen, in
denen es um Exploration geht, ein Zählbonus β/√N(s), das klassische Explorationsverfahren ohne
Unsicherheitsmodell:

    sb3_dqn       SB3 DQN, Zoo-Einstellungen (Deep Sea 15x15 hat keinen Zoo-Eintrag: unsere DQN-Werte)
    sb3_ppo       SB3 PPO, Zoo-Einstellungen inklusive n_envs, Normierung und linearen Plänen
    sb3_zaehler   wie sb3_dqn, plus Zählbonus β/√N(s) (nur Deep Sea 15x15 und MountainCar)
    dqn_zoo, basis_zoo, standard_zoo
                  unsere Agenten mit den Zoo-Einstellungen für DQN (ohne Deep Sea); nur probly verschieden
    standard_zoo_spaet
                  wie standard_zoo, aber ε-Phase und Wechsel zu UCB erst nach 30 % des Budgets
    dqn           unser DQN ohne probly (aus der Testreihe)
    basis         ens_switch_prior (mit probly)
    standard      ens_rainbow-Einstellung der Testreihe (mit probly)

Zwei Budgets:

    kurz   die Schritte der Testreihe (suite.py); Basis, Standard und DQN kommen aus results/suite/short
    zoo    die Schritte aus dem Zoo (CartPole 50k, MountainCar 120k, Acrobot und LunarLander 100k;
           Deep Sea 15x15 60k); Basis und Standard werden dafür neu gerechnet

Bewertet wird wie in der Testreihe: 10 Bewertungspunkte, je 3 Episoden ohne Zufall auf den Startzuständen
10000 bis 10002, normiert mit den Referenzen aus suite.py. Der Zählbonus wird vorher auf den Seeds 100
bis 102 abgestimmt (``--beta-wahl``), getrennt von den Seeds der Auswertung.

    python ohne_probly.py --beta-wahl                          # β für den Zählbonus wählen (Seeds 100-102)
    python ohne_probly.py --budget kurz --seeds $(seq 0 19)
    python ohne_probly.py --budget zoo --seeds $(seq 0 19)
    python ohne_probly.py --budget kurz --seeds $(seq 0 19) --report-only
    python ohne_probly.py --budget zoo --seeds $(seq 20 39) --bis 10:45     # ab 10:45 kein neuer Lauf
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

from agents import make_config
from benchmark import _job
from suite import SHORT_STEPS, iqm, iqm_diff_interval, iqm_interval, normalize, parse_setup, references

ENVS = ["deepsea15", "mountaincar", "acrobot", "cartpole", "lunarlander"]
GYM_IDS = {"mountaincar": "MountainCar-v0", "acrobot": "Acrobot-v1", "cartpole": "CartPole-v1",
           "lunarlander": "LunarLander-v3"}
OUT = Path("results/ohne_probly")
SUITE_OUT = Path("results/suite/short")
STANDARD = "ens_switch_prior:dueling=1,per_alpha=0.6,directed=thompson_ucb,eps_repeat_mu=2.0,per_sigma=0.0"  # Ordner der Testreihe
OURS = {"dqn": "dqn", "basis": "ens_switch_prior", "standard": STANDARD}
# unsere Agenten mit den Zoo-Einstellungen für DQN (Netz, Lernrate, Batch, Puffer, Target, Trainingstakt, ε)
# Name -> (Einstellung, zusätzliche Werte); *_spaet: Wechsel zu UCB erst nach 30 % statt 12 bis 20 %
OURS_ZOO = {"dqn_zoo": ("dqn", {}), "basis_zoo": ("ens_switch_prior", {}), "standard_zoo": (STANDARD, {}),
            "standard_zoo_spaet": (STANDARD, {"eps_decay_frac": 0.3, "switch_frac": 0.3}),
            # T57: Bootstrap-Regel aus dem Atari-Branch (das Mittel der Mitglieder wählt die nächste Aktion)
            "standard_zoo_mittel": (STANDARD, {"bootstrap_action": "mean"}),
            # T58: Bandit über die Stärke der Erkundung (beta 0, 0.5 oder 2 je Episode)
            "standard_zoo_bandit": (STANDARD, {"beta_arms": "0/0.5/2"}),
            # T57: Sicherheits-Fallback auf LunarLander (Regler aus Gymnasium), 10 % der Schritte
            "standard_zoo_fb": (STANDARD, {"fallback_controller": "lunar_heuristic"}),
            "standard_zoo_fb_test": (STANDARD, {"fallback_controller": "lunar_heuristic", "fallback_eval": True}),
            "standard_zoo_fb_zufall": (STANDARD, {"fallback_controller": "lunar_heuristic", "fallback_rule": "random"}),
            "dqn_zoo_fb_zufall": ("dqn", {"fallback_controller": "lunar_heuristic", "fallback_rule": "random"}),
            "dqn_zoo_fb_zufall_test": ("dqn", {"fallback_controller": "lunar_heuristic", "fallback_rule": "random",
                                               "fallback_eval": True})}
FALLBACK_SETUPS = [s for s in OURS_ZOO if "_fb" in s]  # nur LunarLander
ZOO_ENVS = ("mountaincar", "acrobot", "cartpole", "lunarlander")
WITH_PROBLY = ("basis", "standard", "basis_zoo", "standard_zoo", "standard_zoo_spaet", "standard_zoo_mittel",
               "standard_zoo_fb", "standard_zoo_fb_test", "standard_zoo_fb_zufall", "standard_zoo_bandit")
SB3 = ("sb3_dqn", "sb3_ppo", "sb3_zaehler")
COUNT_ENVS = ("deepsea15", "mountaincar")
BUDGETS = {
    "kurz": SHORT_STEPS,
    "zoo": {"deepsea15": 60_000, "mountaincar": 120_000, "acrobot": 100_000, "cartpole": 50_000,
            "lunarlander": 100_000},
}
EVAL_POINTS, EVAL_EPISODES = 10, 3
BETA_GRID = {"deepsea15": [0.01, 0.03, 0.1, 0.3], "mountaincar": [0.1, 0.3, 1.0, 3.0]}
BETA_SEEDS = [100, 101, 102]

# rl-baselines3-zoo, hyperparams/dqn.yml (alle mit policy_kwargs net_arch=[256, 256])
DQN_ZOO = {
    "cartpole": {"learning_rate": 2.3e-3, "batch_size": 64, "buffer_size": 100_000, "learning_starts": 1000,
                 "gamma": 0.99, "target_update_interval": 10, "train_freq": 256, "gradient_steps": 128,
                 "exploration_fraction": 0.16, "exploration_final_eps": 0.04},
    "mountaincar": {"learning_rate": 4e-3, "batch_size": 128, "buffer_size": 10_000, "learning_starts": 1000,
                    "gamma": 0.98, "target_update_interval": 600, "train_freq": 16, "gradient_steps": 8,
                    "exploration_fraction": 0.2, "exploration_final_eps": 0.07},
    "acrobot": {"learning_rate": 6.3e-4, "batch_size": 128, "buffer_size": 50_000, "learning_starts": 0,
                "gamma": 0.99, "target_update_interval": 250, "train_freq": 4, "gradient_steps": -1,
                "exploration_fraction": 0.12, "exploration_final_eps": 0.1},
    "lunarlander": {"learning_rate": 6.3e-4, "batch_size": 128, "buffer_size": 50_000, "learning_starts": 0,
                    "gamma": 0.99, "target_update_interval": 250, "train_freq": 4, "gradient_steps": -1,
                    "exploration_fraction": 0.12, "exploration_final_eps": 0.1},
}
DQN_NET = {"cartpole": [256, 256], "mountaincar": [256, 256], "acrobot": [256, 256], "lunarlander": [256, 256],
           "deepsea15": [64]}
# Deep Sea hat keinen Zoo-Eintrag: dieselben Werte wie unser DQN in der Testreihe (envs.py, AgentConfig)
DQN_ZOO["deepsea15"] = {"learning_rate": 5e-4, "batch_size": 64, "buffer_size": 100_000, "learning_starts": 64,
                        "gamma": 0.99, "target_update_interval": 250, "train_freq": 1, "gradient_steps": 1,
                        "exploration_fraction": 0.3, "exploration_final_eps": 0.05}

# rl-baselines3-zoo, hyperparams/ppo.yml; "lin_x" = linear von x auf 0
PPO_ZOO = {
    "cartpole": {"n_envs": 8, "n_steps": 32, "batch_size": 256, "gae_lambda": 0.8, "gamma": 0.98, "n_epochs": 20,
                 "ent_coef": 0.0, "learning_rate": "lin_0.001", "clip_range": "lin_0.2"},
    "mountaincar": {"normalize": True, "n_envs": 16, "n_steps": 16, "gae_lambda": 0.98, "gamma": 0.99,
                    "n_epochs": 4, "ent_coef": 0.0},
    "acrobot": {"normalize": True, "n_envs": 16, "n_steps": 256, "gae_lambda": 0.94, "gamma": 0.99, "n_epochs": 4,
                "ent_coef": 0.0},
    "lunarlander": {"n_envs": 16, "n_steps": 1024, "batch_size": 64, "gae_lambda": 0.98, "gamma": 0.999,
                    "n_epochs": 4, "ent_coef": 0.01},
    # kein Zoo-Eintrag: SB3-Voreinstellungen wie in T33 (sb3_vergleich.py)
    "deepsea15": {},
}


# ---------------------------------------------------------------- Umgebungen
def make_gym(env_name: str):  # noqa: ANN201
    import gymnasium as gym

    from envs import make_env
    from probly_rl.sb3 import to_gym

    if env_name in GYM_IDS:
        return gym.make(GYM_IDS[env_name])
    return to_gym(make_env(env_name))


def count_wrapper(env, env_name: str, beta: float):  # noqa: ANN001, ANN201
    """Zählbonus β/√N(s) auf die Belohnung beim Lernen; Deep Sea zählt Felder, MountainCar ein 20x20-Gitter."""
    import gymnasium as gym

    class CountBonus(gym.Wrapper):
        def __init__(self, inner) -> None:  # noqa: ANN001
            super().__init__(inner)
            self.counts: dict[bytes, int] = {}
            space = inner.observation_space
            self.low = np.asarray(space.low, np.float64)
            self.high = np.asarray(space.high, np.float64)

        def key(self, obs: np.ndarray) -> bytes:
            if env_name == "deepsea15":
                return np.asarray(obs, np.float32).tobytes()
            cells = np.floor((np.asarray(obs, np.float64) - self.low) / (self.high - self.low) * 20)
            return np.clip(cells, 0, 19).astype(np.int8).tobytes()

        def step(self, action):  # noqa: ANN001, ANN202
            obs, r, term, trunc, info = self.env.step(action)
            k = self.key(obs)
            self.counts[k] = self.counts.get(k, 0) + 1
            return obs, float(r) + beta / np.sqrt(self.counts[k]), term, trunc, info

    return CountBonus(env)


# ---------------------------------------------------------------- SB3-Läufe
def _schedule(value):  # noqa: ANN001, ANN202
    if isinstance(value, str) and value.startswith("lin_"):
        start = float(value[4:])
        return lambda progress: progress * start
    return value


def sb3_run(env_name: str, algo: str, seed: int, steps: int, path: str, beta: float = 0.0) -> str:
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(1)
    eval_env = make_gym(env_name)
    every = steps // EVAL_POINTS
    result = {"env": env_name, "variant": algo, "seed": seed, "total_steps": steps, "eval_steps": [],
              "eval_returns": [], "seconds": 0.0, "config": {}}

    def evaluate(model) -> float:  # noqa: ANN001
        norm = model.get_vec_normalize_env()
        returns = []
        for i in range(EVAL_EPISODES):
            obs, _ = eval_env.reset(seed=10_000 + i)
            total, done = 0.0, False
            while not done:
                x = norm.normalize_obs(obs) if norm is not None else obs
                action, _ = model.predict(x, deterministic=True)
                obs, r, term, trunc, _ = eval_env.step(int(action))
                total += float(r)
                done = term or trunc
            returns.append(total)
        return float(np.mean(returns))

    class Eval(BaseCallback):
        def _on_step(self) -> bool:
            target = (len(result["eval_steps"]) + 1) * every
            if self.num_timesteps >= target and len(result["eval_steps"]) < EVAL_POINTS:
                result["eval_steps"].append(target)
                result["eval_returns"].append(evaluate(self.model))
            return True

    if algo in ("sb3_dqn", "sb3_zaehler"):
        hp = dict(DQN_ZOO[env_name])
        env = make_gym(env_name)
        if algo == "sb3_zaehler":
            env = count_wrapper(env, env_name, beta)
        model = DQN("MlpPolicy", env, seed=seed, verbose=0, policy_kwargs={"net_arch": DQN_NET[env_name]}, **hp)
        result["config"] = {**hp, "net_arch": DQN_NET[env_name], **({"beta": beta} if algo == "sb3_zaehler" else {})}
    else:
        hp = dict(PPO_ZOO[env_name])
        n_envs, normalize_env = hp.pop("n_envs", 1), hp.pop("normalize", False)
        venv = make_vec_env(lambda: make_gym(env_name), n_envs=n_envs, seed=seed)
        if normalize_env:
            venv = VecNormalize(venv, gamma=hp.get("gamma", 0.99))
        kwargs = {k: _schedule(v) for k, v in hp.items()}
        model = PPO("MlpPolicy", venv, seed=seed, verbose=0, **kwargs)
        result["config"] = {**hp, "n_envs": n_envs, "normalize": normalize_env}

    start = time.perf_counter()
    model.learn(steps, callback=Eval())
    while len(result["eval_steps"]) < EVAL_POINTS:  # PPO sammelt in Blöcken; Rest am Ende nachholen
        result["eval_steps"].append((len(result["eval_steps"]) + 1) * every)
        result["eval_returns"].append(evaluate(model))
    result["seconds"] = time.perf_counter() - start
    Path(path).write_text(json.dumps(result))
    return path


# ---------------------------------------------------------------- Ablage
def path_for(budget: str, setup: str, env: str, seed: int) -> Path:
    """Basis, Standard und DQN mit kurzem Budget kommen aus der Testreihe, alles andere aus results/ohne_probly."""
    if setup in OURS and budget == "kurz":
        st = parse_setup(OURS[setup])
        return SUITE_OUT / st.folder / env / f"{st.variant}_seed{seed}.json"
    return OUT / budget / setup / env / f"seed{seed}.json"


def zoo_overrides(env: str) -> dict:
    """Die Zoo-Einstellungen für SB3 DQN, übersetzt in Felder von AgentConfig."""
    hp = DQN_ZOO[env]
    net = DQN_NET[env]
    frac = hp["exploration_fraction"]
    return {
        "lr": hp["learning_rate"], "batch_size": hp["batch_size"], "buffer_size": hp["buffer_size"],
        "learning_starts": hp["learning_starts"], "gamma": hp["gamma"],
        "target_update_steps": hp["target_update_interval"], "train_every": hp["train_freq"],
        "updates_per_step": hp["train_freq"] if hp["gradient_steps"] == -1 else hp["gradient_steps"],
        "eps_decay_frac": frac, "switch_frac": frac, "eps_end": hp["exploration_final_eps"],
        "hidden": net[0], "layers": len(net),
    }


def chosen_beta(env: str) -> float:
    path = OUT / "beta_wahl.json"
    if not path.exists():
        msg = "Erst `python ohne_probly.py --beta-wahl` rechnen."
        raise FileNotFoundError(msg)
    return json.loads(path.read_text())[env]["beta"]


def jobs_for(budget: str, setups: list[str], seeds: list[int]) -> list[tuple]:
    jobs = []
    for setup in setups:
        for env in ENVS:
            if (setup == "sb3_zaehler" and env not in COUNT_ENVS) or (setup in OURS_ZOO and env not in ZOO_ENVS):
                continue
            if setup in FALLBACK_SETUPS and env != "lunarlander":
                continue
            steps = BUDGETS[budget][env]
            for s in seeds:
                path = path_for(budget, setup, env, s)
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                if setup in SB3:
                    beta = chosen_beta(env) if setup == "sb3_zaehler" else 0.0
                    jobs.append(("sb3", (env, setup, s, steps, str(path), beta), steps))
                elif setup in OURS_ZOO:
                    text, extra = OURS_ZOO[setup]
                    st = parse_setup(text)
                    cfg = make_config(env, steps, "short", **{**dict(st.overrides), **zoo_overrides(env), **extra})
                    jobs.append(("ours", (env, st.variant, s, cfg, str(path)), steps))
                else:
                    st = parse_setup(OURS[setup])
                    cfg = make_config(env, steps, "short", **dict(st.overrides))
                    jobs.append(("ours", (env, st.variant, s, cfg, str(path)), steps))
    return sorted(jobs, key=lambda j: -j[2])


def _dispatch(kind: str, args: tuple, deadline: float | None = None) -> str:
    if deadline is not None and time.time() > deadline:
        return ""  # nach --bis: nicht mehr anfangen, derselbe Befehl macht später weiter
    return sb3_run(*args) if kind == "sb3" else _job(args)


def run_jobs(jobs: list[tuple], workers: int | None, deadline: float | None = None) -> None:
    print(f"{len(jobs)} Läufe offen", flush=True)
    start = time.perf_counter()
    skipped = 0
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_dispatch, kind, args, deadline) for kind, args, _ in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            if not f.result():
                skipped += 1
                continue
            p = Path(f.result())
            print(f"  [{i}/{len(jobs)}] {p.parent.parent.name}/{p.parent.name}/{p.stem}"
                  f"  ({time.perf_counter() - start:.0f}s)", flush=True)
    if skipped:
        print(f"{skipped} Läufe wegen --bis nicht begonnen; derselbe Befehl macht weiter.", flush=True)


# ---------------------------------------------------------------- β-Wahl
def beta_selection(workers: int | None) -> None:
    jobs = []
    for env, grid in BETA_GRID.items():
        for beta in grid:
            for s in BETA_SEEDS:
                path = OUT / "beta" / env / f"beta{beta}_seed{s}.json"
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    jobs.append(("sb3", (env, "sb3_zaehler", s, SHORT_STEPS[env], str(path), beta), SHORT_STEPS[env]))
    run_jobs(jobs, workers)
    refs = references(list(BETA_GRID), SUITE_OUT)
    choice, lines = {}, ["β-Wahl für den Zählbonus (Seeds 100 bis 102, kurzes Budget): normierter Return am Ende"]
    for env, grid in BETA_GRID.items():
        scores = {}
        for beta in grid:
            ends = [json.loads((OUT / "beta" / env / f"beta{beta}_seed{s}.json").read_text())["eval_returns"][-1]
                    for s in BETA_SEEDS]
            scores[beta] = float(np.mean(normalize(np.array(ends), refs[env])))
        best = max(scores, key=lambda b: scores[b])
        choice[env] = {"beta": best, "scores": scores}
        lines.append(f"  {env:12} " + "  ".join(f"β={b}: {v:.2f}" for b, v in scores.items()) + f"  -> β = {best}")
    (OUT / "beta_wahl.json").write_text(json.dumps(choice, indent=2))
    print("\n".join(lines))
    (OUT / "beta_wahl.txt").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Bericht
def load(budget: str, setup: str, env: str, seeds: list[int]) -> np.ndarray | None:
    ends = [json.loads(p.read_text())["eval_returns"][-1] for s in seeds
            if (p := path_for(budget, setup, env, s)).exists()]
    return np.array(ends) if len(ends) == len(seeds) else None


def success(env: str, ends: np.ndarray) -> str:
    if env == "deepsea15":
        return f"gelöst {(ends > 0.5).sum()}/{len(ends)}"
    if env == "mountaincar":
        return f"oben {(ends > -200).sum()}/{len(ends)}"
    if env == "acrobot":
        return f"gescheitert {(ends <= -500).sum()}/{len(ends)}"
    return ""


def fallback_report(budget: str, seeds: list[int], refs: dict) -> list[str]:
    """T57: LunarLander mit Sicherheits-Fallback, gegen dieselben Läufe ohne."""
    names = ["dqn_zoo", "standard_zoo", *FALLBACK_SETUPS]
    rows = {}
    for st in names:
        paths = [path_for(budget, st, "lunarlander", s) for s in seeds]
        if all(p.exists() for p in paths):
            rows[st] = [json.loads(p.read_text()) for p in paths]
    if len(rows) <= 2:
        return []
    lines = ["", "T57: LunarLander mit Sicherheits-Fallback (Regler aus Gymnasium, Quantil 0.9)",
             f"  {'Einstellung':26} {'normiert':>8} {'Median':>8} {'Fallback Training':>18} {'Fallback Test':>14}"
             "   p gegen standard_zoo / dqn_zoo"]
    ends = {st: np.array([r["eval_returns"][-1] for r in rs]) for st, rs in rows.items()}
    for st, rs in rows.items():
        train = np.mean([r.get("fallback_steps", 0) / r["total_steps"] for r in rs])
        test = [np.mean(r["fallback_eval_rate"][-1:]) for r in rs if r.get("fallback_eval_rate")]
        ps = []
        for other in ("standard_zoo", "dqn_zoo"):
            if other in ends and other != st:
                ps.append(f"{mannwhitneyu(ends[st], ends[other], alternative='two-sided').pvalue:.3f}")
            else:
                ps.append("-")
        lines.append(f"  {st:26} {normalize(ends[st], refs['lunarlander']).mean():8.2f} {np.median(ends[st]):8.1f} "
                     f"{100 * train:17.1f}% {(f'{100 * np.mean(test):.1f}%' if test else '-'):>14}   {' / '.join(ps)}")
    return lines


def report(budget: str, seeds: list[int]) -> str:
    refs = references(ENVS, SUITE_OUT)
    setups = [st for st in list(OURS) + list(SB3) + list(OURS_ZOO) if st not in FALLBACK_SETUPS]
    data = {st: {env: v for env in ENVS if (v := load(budget, st, env, seeds)) is not None} for st in setups}
    lines = [f"T54, Budget {budget}, Seeds {seeds[0]} bis {seeds[-1]} ({len(seeds)} je Umgebung)",
             "Normierter Return am Ende (Mittel), Rohwert im Median, Erfolg; * = mit probly", ""]
    best_without: dict[str, str] = {}
    for env in ENVS:
        lines.append(f"{env} ({BUDGETS[budget][env]} Schritte)")
        rows = [(st, data[st][env]) for st in setups if env in data[st]]
        for st, ends in rows:
            mark = "*" if st in WITH_PROBLY else " "
            norm = normalize(ends, refs[env]).mean()
            lines.append(f"  {mark} {st:12} {norm:6.2f}   Median {np.median(ends):8.1f}   {success(env, ends)}")
        without = [(st, normalize(e, refs[env]).mean()) for st, e in rows if st not in WITH_PROBLY]
        if without:
            best_without[env] = max(without, key=lambda x: x[1])[0]
            b = data[best_without[env]][env]
            for st in WITH_PROBLY:
                if st in data and env in data[st]:
                    p = mannwhitneyu(data[st][env], b, alternative="two-sided").pvalue if np.ptp(
                        np.concatenate([data[st][env], b])) > 0 else 1.0
                    extra = ""
                    if env in ("deepsea15", "mountaincar"):
                        thr = 0.5 if env == "deepsea15" else -200
                        table = [[(data[st][env] > thr).sum(), (data[st][env] <= thr).sum()],
                                 [(b > thr).sum(), (b <= thr).sum()]]
                        extra = f", Fisher p = {fisher_exact(table).pvalue:.3f}"
                    lines.append(f"    {st} gegen das beste ohne probly ({best_without[env]}): "
                                 f"Mann-Whitney p = {p:.3f}{extra}")
        lines.append("")

    complete = [st for st in setups if all(env in data[st] for env in ENVS)]
    lines.append("Gesamtwert über die fünf Umgebungen (IQM der normierten Endwerte, 95-%-Intervall)")
    ends_of = {st: [normalize(data[st][env], refs[env]) for env in ENVS] for st in complete}
    if len(best_without) == len(ENVS) and all(env in data[best_without[env]] for env in ENVS):
        ends_of["bestes_ohne"] = [normalize(data[best_without[env]][env], refs[env]) for env in ENVS]
        complete.append("bestes_ohne")
    for st in complete:
        lo, hi = iqm_interval(ends_of[st])
        mark = "*" if st in WITH_PROBLY else " "
        lines.append(f"  {mark} {st:12} {iqm(np.concatenate(ends_of[st])):5.2f} [{lo:.2f}, {hi:.2f}]")
    if "bestes_ohne" in ends_of:
        lines.append("  bestes_ohne = je Umgebung das beste Verfahren ohne probly, im Nachhinein gewählt ("
                     + ", ".join(f"{e}: {best_without[e]}" for e in ENVS) + "); das bevorzugt die Gegenseite")
        lines.append("")
        for st in WITH_PROBLY:
            if st in ends_of:
                d, dlo, dhi = iqm_diff_interval(ends_of[st], ends_of["bestes_ohne"])
                lines.append(f"  {st} − bestes_ohne: {d:+.2f} [{dlo:+.2f}, {dhi:+.2f}]")
        for st in ("sb3_dqn", "sb3_ppo"):
            if st in ends_of and "standard" in ends_of:
                d, dlo, dhi = iqm_diff_interval(ends_of["standard"], ends_of[st])
                lines.append(f"  standard − {st}: {d:+.2f} [{dlo:+.2f}, {dhi:+.2f}]")
    zoo = [st for st in ("dqn_zoo", "basis_zoo", "standard_zoo", "standard_zoo_spaet", "standard_zoo_mittel",
                         "standard_zoo_bandit", "sb3_dqn")
           if all(e in data[st] for e in ZOO_ENVS)]
    if "dqn_zoo" in zoo:
        lines += ["", "Gleiche Zoo-Einstellungen, nur probly verschieden (ohne Deep Sea: dort gibt es keine): IQM über "
                  + ", ".join(ZOO_ENVS)]
        z = {st: [normalize(data[st][e], refs[e]) for e in ZOO_ENVS] for st in zoo}
        for st in zoo:
            lo, hi = iqm_interval(z[st])
            mark = "*" if st in WITH_PROBLY else " "
            lines.append(f"  {mark} {st:12} {iqm(np.concatenate(z[st])):5.2f} [{lo:.2f}, {hi:.2f}]")
        for a, b in (("basis_zoo", "dqn_zoo"), ("standard_zoo", "dqn_zoo"), ("standard_zoo_spaet", "dqn_zoo"),
                     ("standard_zoo_spaet", "standard_zoo"), ("standard_zoo_mittel", "standard_zoo"),
                     ("standard_zoo_bandit", "standard_zoo"), ("standard_zoo_bandit", "dqn_zoo"),
                     ("standard_zoo", "sb3_dqn"), ("dqn_zoo", "sb3_dqn")):
            if a in z and b in z:
                d, dlo, dhi = iqm_diff_interval(z[a], z[b])
                lines.append(f"  {a} − {b}: {d:+.2f} [{dlo:+.2f}, {dhi:+.2f}]")
    lines += fallback_report(budget, seeds, refs)
    secs = {st: np.mean([json.loads(p.read_text())["seconds"] for env in ENVS for s in seeds
                         if (p := path_for(budget, st, env, s)).exists()] or [np.nan]) for st in setups}
    lines += ["", "Rechenzeit je Lauf im Mittel: " + ", ".join(f"{st} {v:.0f} s" for st, v in secs.items()
                                                              if not np.isnan(v))]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budget", choices=list(BUDGETS), default="kurz")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    p.add_argument("--setups", nargs="+", default=None, choices=list(OURS) + list(SB3) + list(OURS_ZOO),
                   help="Standard: alle (mit kurzem Budget ohne Basis, Standard, DQN: die liegen schon vor)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--beta-wahl", action="store_true", help="β des Zählbonus auf den Seeds 100 bis 102 wählen")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--bis", default=None, help="Uhrzeit HH:MM, ab der kein neuer Lauf mehr beginnt")
    args = p.parse_args()
    deadline = None
    if args.bis:
        h, m = map(int, args.bis.split(":"))
        now = dt.datetime.now()
        target = now.replace(hour=h, minute=m, second=0, microsecond=0)
        deadline = (target if target > now else target + dt.timedelta(days=1)).timestamp()
    if args.beta_wahl:
        beta_selection(args.workers)
        return
    if not args.report_only:
        main_zoo = ["dqn_zoo", "basis_zoo", "standard_zoo"]
        setups = args.setups or ([*SB3, *main_zoo] if args.budget == "kurz" else ["basis", "standard", *SB3, *main_zoo])
        run_jobs(jobs_for(args.budget, setups, args.seeds), args.workers, deadline)
    text = report(args.budget, args.seeds)
    print("\n" + text)
    (OUT / args.budget).mkdir(parents=True, exist_ok=True)
    (OUT / args.budget / "summary_t54.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
