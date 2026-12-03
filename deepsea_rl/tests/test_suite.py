"""Tests für die Testreihe suite.py: Einstellungen lesen, Normierung, IQM, „schadet nirgends“."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import suite
from suite import Setup, iqm, iqm_diff_interval, iqm_interval, normalize, parse_setup, report


def test_parse_setup_reads_values_in_the_field_type():
    st = parse_setup("ens_switch_prior:target_bonus=0.1,n_step=2,train_backbone=0")
    assert st.variant == "ens_switch_prior"
    assert dict(st.overrides) == {"target_bonus": 0.1, "n_step": 2, "train_backbone": False}
    assert st.folder == "ens_switch_prior__target_bonus-0.1_n_step-2_train_backbone-0"
    assert parse_setup("dqn") == Setup("dqn", "dqn")


@pytest.mark.parametrize("text", ["gibtsnicht", "dqn:beta", "dqn:unbekannt=1", "dqn:total_steps=5"])
def test_parse_setup_rejects_unknown_things(text):
    with pytest.raises(ValueError):
        parse_setup(text)


def test_every_suite_env_has_references_and_steps():
    for env in suite.SUITE_ENVS:
        assert env in suite.REFERENCES and env in suite.SHORT_STEPS
    assert suite.steps_for("deepsea15", "short") == 30_000
    assert suite.steps_for("deepsea15", "smoke") == 300


def test_normalize_and_iqm():
    assert normalize(-110.0, (-200.0, -110.0)) == 1.0
    assert normalize(-200.0, (-200.0, -110.0)) == 0.0
    assert iqm(np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0])) == 1.0  # Ausreißer fallen weg
    lo, hi = iqm_interval([np.array([0.5, 0.5, 0.5]), np.array([1.0, 1.0, 1.0])])
    assert lo <= hi
    assert iqm_interval([np.full(4, 0.3)]) == pytest.approx((0.3, 0.3))


def test_iqm_diff_interval():
    a, b = [np.full(5, 0.8), np.full(5, 0.6)], [np.full(5, 0.5), np.full(5, 0.3)]
    assert iqm_diff_interval(a, b) == pytest.approx((0.3, 0.3, 0.3))
    rng = np.random.default_rng(0)
    noisy = [rng.normal(0.5, 0.2, 10), rng.normal(0.5, 0.2, 10)]
    d, lo, hi = iqm_diff_interval(noisy, noisy)
    assert d == 0.0 and lo < 0.0 < hi


def test_fixed_policy_reference_is_computed_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(suite.REFERENCES, "cartpole", suite.Reference(None, 475.0, "Test", fixed_action=0))
    monkeypatch.setattr(suite, "fixed_policy_return", lambda env, a: calls.append(env) or 9.0)
    assert suite.references(["cartpole"], tmp_path) == {"cartpole": (9.0, 475.0)}
    assert suite.references(["cartpole"], tmp_path) == {"cartpole": (9.0, 475.0)}
    assert calls == ["cartpole"]
    assert json.loads((tmp_path / "referenzen.json").read_text()) == {"cartpole": 9.0}


def test_fixed_policy_return_on_deepsea():
    # immer Aktion 0 auf Deep Sea: das Ziel wird mit der festen Karte nie erreicht, Return <= 0
    assert suite.fixed_policy_return("deepsea10", 0) <= 0.0


def test_report_flags_harm_only_with_test_support(monkeypatch):
    for env in ("a", "b", "c"):
        monkeypatch.setitem(suite.REFERENCES, env, suite.Reference(0.0, 1.0, ""))
    refs = {"a": (0.0, 1.0), "b": (0.0, 1.0), "c": (0.0, 1.0)}
    base = [0.50, 0.52, 0.48, 0.51, 0.49]
    data = {
        "dqn": {e: {"end": base, "curve": base} for e in refs},
        "ens_eps": {
            "a": {"end": [0.90, 0.92, 0.88, 0.91, 0.89], "curve": base},  # klar besser
            "b": {"end": [0.20, 0.22, 0.18, 0.21, 0.19], "curve": base},  # klar schlechter
            "c": {"end": [0.95, 0.95, 0.0, 0.0, 0.0], "curve": base},  # im Mittel schlechter, streut aber
        },
    }
    text, numbers = report(data, refs, [parse_setup("dqn"), parse_setup("ens_eps")], parse_setup("dqn"), 0.1)
    vs = numbers["setups"]["ens_eps"]["vs_basis"]
    assert vs["harms"] == ["b"] and vs["suspect"] == ["c"] and vs["better"] == ["a"]
    assert vs["diff"]["a"] == pytest.approx(0.4) and vs["diff"]["b"] == pytest.approx(-0.3)
    assert vs["p_less"]["b"] < 0.05 < vs["p_less"]["c"]
    assert "nein: b -0.30 (p = 0.004)" in text and "Verdacht: c" in text and "gesichert besser in 1 von 3" in text
    assert vs["iqm_diff_interval"][0] <= vs["iqm_diff"] <= vs["iqm_diff_interval"][1] and "IQM " in text
    assert numbers["setups"]["dqn"]["iqm_end"] == pytest.approx(0.5)


def test_report_leaves_safety_only_envs_out_of_total(monkeypatch):
    monkeypatch.setitem(suite.REFERENCES, "a", suite.Reference(0.0, 1.0, ""))
    monkeypatch.setitem(suite.REFERENCES, "g", suite.Reference(0.0, 1.0, "", in_total=False))
    refs = {"a": (0.0, 1.0), "g": (0.0, 1.0)}
    low, high = [0.50, 0.52, 0.48, 0.51, 0.49], [0.10, 0.12, 0.08, 0.11, 0.09]
    data = {"dqn": {"a": {"end": low, "curve": low}, "g": {"end": low, "curve": low}},
            "ens_eps": {"a": {"end": low, "curve": low}, "g": {"end": high, "curve": high}}}
    setups, basis = [parse_setup("dqn"), parse_setup("ens_eps")], parse_setup("dqn")
    text, numbers = report(data, refs, setups, basis, 0.1)
    vs = numbers["setups"]["ens_eps"]["vs_basis"]
    assert numbers["total_envs"] == ["a"] and vs["iqm_diff"] == pytest.approx(0.0)
    assert vs["harms"] == ["g"] and "ohne g (nur für" in text  # zählt weiter für „schadet“
    _, numbers = report(data, refs, setups, basis, 0.1, all_in_total=True)
    assert numbers["total_envs"] == ["a", "g"] and numbers["setups"]["ens_eps"]["vs_basis"]["iqm_diff"] < 0


def test_compare_without_spread_or_with_few_seeds():
    assert suite.compare([1.0, 1.0], [1.0, 1.0], (0.0, 1.0), 0.1, 0.05)[3] == ""
    # zwei gegen zwei Seeds: der Test kann p < 0.05 gar nicht erreichen, also nur Verdacht
    assert suite.compare([0.0, 0.0], [1.0, 1.0], (0.0, 1.0), 0.1, 0.05)[3] == "verdacht"


def test_seeds_per_env():
    assert suite.seeds_for("deepsea15", None) == [0, 1, 2, 3, 4]
    assert suite.seeds_for("glucose-adolescent1", None) == list(range(10))
    assert suite.seeds_for("glucose-adolescent1", [3]) == [3]


@pytest.mark.e2e
def test_suite_smoke_run(tmp_path):
    root = Path(__file__).resolve().parent.parent
    cmd = [sys.executable, "suite.py", "--budget", "smoke", "--seeds", "0", "--envs", "deepsea15", "cartpole",
           "--setups", "dqn", "ens_switch_prior:beta=1.0", "--workers", "2", "--out", str(tmp_path)]
    done = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr
    numbers = json.loads((tmp_path / "summary.json").read_text())
    assert numbers["envs"] == ["deepsea15", "cartpole"]
    assert set(numbers["setups"]) == {"dqn", "ens_switch_prior:beta=1.0"}
    assert "vs_basis" in numbers["setups"]["ens_switch_prior:beta=1.0"]
    assert (tmp_path / "ens_switch_prior__beta-1.0" / "cartpole" / "ens_switch_prior_seed0.json").exists()
