"""Tests für das ETH-Modell (glucose_rl/eth): python -m pytest tests -q"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

from glucose_rl.env import GlucoseEnv
from glucose_rl.eth import ETH_ALL, SPORT_CONDITIONS, ETHGlucoseEnv, build_patient
from glucose_rl.eth.model import ETH_ROOT
from glucose_rl.factory import glucose_env_class, load_config


def _bb_day(env, seed):
    env.reset(seed=seed)
    bgs, ins, done = [], [], False
    while not done:
        rate = env.bb_rate()
        _, _, term, trunc, info = env.step_insulin(rate)
        bgs.append(info["bg"])
        ins.append(env._pump.basal(rate))
        done = term or trunc
    return np.array(bgs), np.array(ins)


def test_matches_original_eth_code():
    """Gleiche Eingaben (Mahlzeiten, Insulin je Minute, Sport) -> derselbe Verlauf wie compute_glucose_replay."""
    env = ETHGlucoseEnv(patients=["eth_standard"], seed=3, sport_intensity=0.6, sport_minutes=60, episode_hours=12)
    bgs, ins = _bb_day(env, seed=3)
    p = env._patient
    u_min = np.repeat(ins, 3) * 1e6  # µU/min je Minute
    n = len(u_min) + 1
    ub = np.concatenate([[p.basal_rate * 1e6], u_min[1:], [0.0]])  # ub[0] legt nur den Startzustand fest
    ub[0] = p.basal_rate * 1e6
    u = np.zeros(n)
    u[0] = u_min[0] - ub[0]

    sys.path.insert(0, str(ETH_ROOT))
    cwd = os.getcwd()
    os.chdir(ETH_ROOT)  # der ETH-Code liest params_insulin.csv relativ
    try:
        from functions.PAmodel import compute_glucose_replay

        g0 = env._y_start[4] / p.params["Vg"]
        ref = compute_glucose_replay(p.params, [p.Gb, p.Ib], p.weight, env._AC[:n], env._meals_g[:n] * 1000.0, u, ub, G0=g0)
    finally:
        os.chdir(cwd)
        sys.path.remove(str(ETH_ROOT))
    ref_steps = ref.G.to_numpy()[1:].reshape(-1, 3).mean(1)  # Mittel je 3-min-Schritt, wie die Umgebung
    assert np.allclose(ref_steps[: len(bgs)], bgs, rtol=0, atol=1e-6)


def test_observation_and_info_like_simglucose():
    sim = GlucoseEnv(patients=["adult#001"], seed=0, bolus_deadzone=0.8, max_bolus_carbs=50)
    eth = ETHGlucoseEnv(patients=["eth_patient3"], seed=0, bolus_deadzone=0.8, max_bolus_carbs=50)
    assert eth.observation_space == sim.observation_space and eth.action_space == sim.action_space
    obs, info = eth.reset(seed=0)
    assert obs.shape == sim.observation_space.shape and np.all(np.isfinite(obs))
    obs, r, term, trunc, info = eth.step(np.zeros(2, dtype=np.float32))
    for key in ("bg", "cgm", "insulin", "meal", "time", "risk", "patient_name"):
        assert key in info
    assert np.isclose(eth.action_to_rate(np.array([0.0, -1.0])), eth.basal_rate)


@pytest.mark.parametrize("name", ETH_ALL)
def test_basal_keeps_target_at_rest(name):
    env = ETHGlucoseEnv(patients=[name], seed=1, episode_hours=6, sensor_delay_min=0.0)
    env.reset(seed=1)
    env._meals_g[:] = 0.0
    env._Ra[:] = 0.0
    p = env._patient
    env._y[4] = env.target_bg * p.params["Vg"]
    env._y[5] = p.params["p4"] / p.params["p5"] * env._y[4]
    for _ in range(100):
        _, _, _, _, info = env.step_insulin(env.basal_rate)
    assert abs(info["bg"] - env.target_bg) < 2.0


def test_sport_lowers_glucose_same_meals():
    rest = ETHGlucoseEnv(patients=["eth_standard"], seed=7, **SPORT_CONDITIONS["E0_ohne_sport"])
    sport = ETHGlucoseEnv(patients=["eth_standard"], seed=7, **SPORT_CONDITIONS["E2_sport_60pct_60min"])
    bg_rest, _ = _bb_day(rest, 7)
    bg_sport, _ = _bb_day(sport, 7)
    assert np.array_equal(rest._meals_g, sport._meals_g)
    start = sport.sport_start_min // 3
    assert 8 * 60 <= (sport.sim.start_time.hour * 60 + sport.sport_start_min) % 1440 <= 18 * 60
    assert bg_sport[start : start + 40].min() < bg_rest[start : start + 40].min() - 10


def test_therapy_values_derived_from_basal():
    p = build_patient("eth_standard")
    assert np.isclose(p.TDI, 2 * p.basal_rate * 1440)
    assert np.isclose(p.CR, 500 / p.TDI) and np.isclose(p.CF, 1800 / p.TDI)
    assert 16 < p.CR < 18  # ETH-Code nutzt pauschal ICR = 17


def test_simulator_switch():
    cfg = load_config("configs/default.yaml")
    assert cfg["simulator"] == "simglucose" and glucose_env_class(cfg) is GlucoseEnv
    del cfg["simulator"]  # alte Läufe ohne Eintrag -> simglucose
    assert glucose_env_class(cfg) is GlucoseEnv
    cfg["simulator"] = "eth"
    cfg["env"]["patients"] = ["eth_patient1"]
    env = glucose_env_class(cfg)(**cfg["env"], seed=0)
    assert isinstance(env, ETHGlucoseEnv)
    with pytest.raises(ValueError):
        glucose_env_class(cfg)(**{**cfg["env"], "patients": ["adult#001"]})


def test_eth_through_wrapper_and_training(tmp_path):
    import copy

    from glucose_rl.factory import build_training

    cfg = copy.deepcopy(load_config("configs/sac_continuous.yaml"))
    cfg.update(device="cpu", simulator="eth")
    cfg["env"]["patients"] = ["eth_children"]
    cfg["eth"].update(sport_intensity=0.6, sport_minutes=60)
    cfg["agent"]["hyperparams"].update(learning_starts=50, batch_size=32)
    cfg["influence"]["warmup_steps"] = 10
    model, vec_env, _ = build_training(cfg, str(tmp_path))
    model.learn(total_timesteps=120)
    assert isinstance(vec_env.envs[0].unwrapped, ETHGlucoseEnv)
    vec_env.close()


def test_eval_eth_runs_with_saved_agent(tmp_path):
    """eval_eth.py-Pfad: gespeicherter Agent + Unsicherheitsmodell, ETH-Umgebung über evaluate.run_episode."""
    import copy

    import evaluate
    from glucose_rl.factory import build_training

    cfg = copy.deepcopy(load_config("configs/sac_continuous.yaml"))
    cfg["device"] = "cpu"
    cfg["agent"]["hyperparams"].update(learning_starts=50, batch_size=32)
    cfg["influence"]["warmup_steps"] = 10
    model, vec_env, estimator = build_training(cfg, str(tmp_path))
    model.learn(total_timesteps=60)
    vec_env.close()
    cfg["simulator"] = "eth"
    cfg["env"]["episode_hours"] = 2
    cfg["eth"] = dict(SPORT_CONDITIONS["E3_sport_90pct_30min"])
    for mode in ("agent+fallback", "agent", "bb"):
        df = evaluate.run_episode(cfg, model, estimator, "eth_patient2", 1000, mode)
        assert isinstance(df, pd.DataFrame) and len(df) > 0 and df.bg.notna().all()
