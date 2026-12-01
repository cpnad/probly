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
