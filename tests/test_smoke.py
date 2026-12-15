"""Schnelle Funktionstests: python -m pytest tests -q"""

import numpy as np
import pytest

from glucose_rl import GlucoseEnv, InfluenceConfig, UncertaintyConfig, UncertaintyEstimator, UncertaintyWrapper


def test_env_step():
    env = GlucoseEnv(seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    obs, r, term, trunc, info = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert np.isfinite(r) and 0 < info["bg"] < 1000


@pytest.mark.parametrize("method", ["ensemble", "dropout"])
def test_uncertainty_pipeline(method):
    env = GlucoseEnv(seed=0)
    est = UncertaintyEstimator(env.observation_space.shape[0], 1, UncertaintyConfig(method=method, batch_size=32))
    infl = InfluenceConfig(warmup_steps=40)
    wenv = UncertaintyWrapper(env, est, infl)
    wenv.reset(seed=0)
    for t in range(80):
        _, _, term, trunc, info = wenv.step(wenv.action_space.sample())
        if t == 39:
            assert est.train(5) is not None
            est.refresh_reference(256)
    assert np.isfinite(info["unc_epistemic"]) and info["unc_epistemic"] >= 0
    assert np.isfinite(info["unc_aleatoric"])
    assert isinstance(info["fallback"], bool)


def test_expand_patients():
    from glucose_rl.env import ALL_PATIENTS, expand_patients

    assert len(expand_patients("all")) == 30
    assert expand_patients("adult#001-003") == ["adult#001", "adult#002", "adult#003"]
    assert len(expand_patients(["child", "-child#001"])) == 9
    assert set(expand_patients("adolescent")) <= set(ALL_PATIENTS)
    with pytest.raises(ValueError):
        expand_patients("adult#011")


def test_bolus_action_and_patients():
    env = GlucoseEnv(patients=["child#001", "adult#001"], learn_bolus=True, seed=0)
    assert env.action_space.shape == (2,)
    env.reset(seed=0)
    no_bolus = env.action_to_rate(np.array([0.0, -1.0]))
    with_bolus = env.action_to_rate(np.array([0.0, 1.0]))
    assert np.isclose(no_bolus, env.basal_rate)
    assert with_bolus > 10 * no_bolus
    _, info = env.reset(options={"patient": "adult#001"})
    assert info["patient_name"] == "adult#001"


def test_discrete_actions_match_continuous_range():
    import gymnasium as gym

    cont = GlucoseEnv(patients=["adult#001"], seed=0, bolus_deadzone=0.8, max_bolus_carbs=50)
    disc = GlucoseEnv(patients=["adult#001"], seed=0, action_type="discrete", max_bolus_carbs=50)
    assert isinstance(disc.action_space, gym.spaces.MultiDiscrete)
    assert list(disc.action_space.nvec) == [7, 5]
    cont.reset(seed=0)
    disc.reset(seed=0)
    # mittlere Basal-Stufe ohne Bolus = normale Basalrate
    assert np.isclose(disc.action_to_rate([3, 0]), disc.basal_rate)
    # Extreme stimmen mit den kontinuierlichen Grenzen überein
    assert np.isclose(disc.action_to_rate([0, 0]), cont.action_to_rate([-1.0, -1.0]))
    assert np.isclose(disc.action_to_rate([6, 4]), cont.action_to_rate([1.0, 1.0]))
    # Raten steigen monoton mit dem Index
    basal = [disc.action_to_rate([i, 0]) for i in range(7)]
    bolus = [disc.action_to_rate([3, j]) for j in range(5)]
    assert np.all(np.diff(basal) > 0) and np.all(np.diff(bolus) > 0)
    obs, r, *_ = disc.step(disc.action_space.sample())
    assert obs.shape == disc.observation_space.shape and np.isfinite(r)


def test_discrete_without_bolus():
    import gymnasium as gym

    env = GlucoseEnv(seed=0, action_type="discrete", learn_bolus=False, basal_levels=5)
    assert isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 5
    env.reset(seed=0)
    env.step(2)


def test_discrete_ppo_learns_one_rollout(tmp_path):
    import copy

    from glucose_rl.factory import build_training, load_config

    cfg = copy.deepcopy(load_config("configs/ppo_discrete.yaml"))
    cfg["device"] = "cpu"
    cfg["agent"]["hyperparams"]["n_steps"] = 64
    cfg["agent"]["hyperparams"]["batch_size"] = 32
    cfg["influence"]["warmup_steps"] = 10
    model, vec_env, _ = build_training(cfg, str(tmp_path))
    model.learn(total_timesteps=128)
    action, _ = model.predict(vec_env.reset(), deterministic=True)
    assert action.shape == (1, 2)
    vec_env.close()


def test_flat_discrete_matches_multi():
    multi = GlucoseEnv(patients=["adult#001"], seed=0, action_type="discrete")
    flat = GlucoseEnv(patients=["adult#001"], seed=0, action_type="discrete", discrete_layout="flat")
    assert flat.action_space.n == 35
    multi.reset(seed=0)
    flat.reset(seed=0)
    for i in range(35):
        assert np.isclose(flat.action_to_rate(np.int64(i)), multi.action_to_rate([i // 5, i % 5]))


@pytest.mark.parametrize("config", ["configs/dqn_discrete.yaml", "configs/ensdqn_discrete.yaml", "configs/sac_continuous.yaml"])
def test_offpolicy_variants_learn(tmp_path, config):
    import copy

    from glucose_rl.factory import build_training, load_config

    cfg = copy.deepcopy(load_config(config))
    cfg["device"] = "cpu"
    cfg["agent"]["hyperparams"].update(learning_starts=50, batch_size=32)
    cfg["influence"]["warmup_steps"] = 10
    model, vec_env, _ = build_training(cfg, str(tmp_path))
    model.learn(total_timesteps=120)
    obs = vec_env.reset()
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape[0] == 1
    vec_env.close()


def test_algo_action_space_checks():
    from glucose_rl.factory import get_algo, load_config

    cfg = load_config("configs/dqn_discrete.yaml")
    cfg["env"]["action_type"] = "continuous"
    with pytest.raises(SystemExit):
        get_algo(cfg)
    cfg = load_config("configs/sac_continuous.yaml")
    cfg["env"]["action_type"] = "discrete"
    with pytest.raises(SystemExit):
        get_algo(cfg)


def test_ensemble_dqn_uncertainty_and_lcb():
    import torch as th

    from glucose_rl.ensemble_dqn import EnsembleDQN, q_ensemble_uncertainty

    env = GlucoseEnv(seed=0, action_type="discrete", discrete_layout="flat")
    model = EnsembleDQN("MlpPolicy", env, policy_kwargs=dict(net_arch=[16], n_heads=4), device="cpu", seed=0)
    obs, _ = env.reset(seed=0)
    q = model.q_net.all_q(th.as_tensor(obs[None]))
    assert q.shape == (4, 1, 35)
    unc = q_ensemble_uncertainty(q.detach())
    assert float(unc["epistemic"][0]) >= 0 and float(unc["q_std"][0]) > 0
    model.set_act_beta(0.0)
    mean_scores = model.q_net(th.as_tensor(obs[None])).detach()
    model.set_act_beta(1.0)
    lcb_scores = model.q_net(th.as_tensor(obs[None])).detach()
    assert th.allclose(mean_scores - q.std(0, unbiased=False).detach(), lcb_scores, atol=1e-6)


@pytest.mark.parametrize("dist,cont_bolus", [("gaussian", 0.212), ("uniform", 0.10)])
def test_start_distribution_matches_continuous(dist, cont_bolus):
    env = GlucoseEnv(seed=0, action_type="discrete", discrete_layout="flat", start_distribution=dist,
                     bolus_deadzone=0.8, max_bolus_carbs=50)
    basal_p, bolus_p = env.start_level_probs()
    assert np.isclose(basal_p.sum(), 1) and np.isclose(bolus_p.sum(), 1)
    assert abs((1 - bolus_p[0]) - cont_bolus) < 0.03  # Bolus-Anteil wie kontinuierlich (Totzone)
    assert np.allclose(basal_p, basal_p[::-1], atol=1e-3)  # symmetrisch um die normale Basalrate
    env.action_space.seed(0)
    samples = np.array([env.action_space.sample() for _ in range(4000)])
    assert env.action_space.contains(samples[0])
    assert abs(np.mean(samples % 5 != 0) - (1 - bolus_p[0])) < 0.03


def test_ppo_discrete_start_policy_aligned(tmp_path):
    import copy

    from glucose_rl.factory import build_training, load_config

    cfg = copy.deepcopy(load_config("configs/ppo_discrete.yaml"))
    cfg["device"] = "cpu"
    model, vec_env, _ = build_training(cfg, str(tmp_path))
    obs = vec_env.reset()
    acts = np.array([model.predict(obs, deterministic=False)[0][0] for _ in range(2000)])
    assert abs(np.mean(acts[:, 1] > 0) - 0.21) < 0.04
    vec_env.close()
