"""Tests für probly_rl ohne den Rest von deepsea_rl (für die eigene Ablage, T2).

Diese Datei nutzt nur probly_rl, gymnasium und eine kleine eigene Umgebung. Sie kann beim Umzug
von probly_rl mitwandern.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

from probly_rl import STANDARD_SETTINGS, AgentConfig, UncertaintyDQN

ROOT = Path(__file__).resolve().parents[1]


class Chain:
    """Kette mit n Zuständen: Aktion 1 geht nach rechts, Aktion 0 zurück zum Anfang. Belohnung 1 am Ende."""

    name = "chain"
    n_actions = 2

    def __init__(self, n: int = 5) -> None:
        self.n = n
        self.obs_dim = n
        self.max_episode_steps = n + 2
        self.pos = 0

    def _obs(self) -> np.ndarray:
        obs = np.zeros(self.n, dtype=np.float32)
        obs[self.pos] = 1.0
        return obs

    def reset(self, seed: int) -> np.ndarray:  # noqa: ARG002
        self.pos = 0
        return self._obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool]:
        self.pos = self.pos + 1 if action == 1 else 0
        done = self.pos == self.n - 1
        return self._obs(), float(done), done, False


def test_probly_rl_imports_nothing_from_the_experiments():
    experiments = {p.stem for p in ROOT.glob("*.py")} - {"probly_rl"}
    for path in (ROOT / "probly_rl").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            assert not set(names) & experiments, f"{path.name} importiert {set(names) & experiments}"


def test_standard_config_sets_the_building_blocks_and_takes_overrides():
    cfg = AgentConfig.standard(total_steps=500, per_alpha=0.5)
    assert cfg.dueling is True and cfg.directed == "thompson_ucb" and cfg.eps_repeat_mu == 2.0
    assert cfg.per_sigma == 0.0 and cfg.per_alpha == 0.5 and cfg.total_steps == 500
    assert cfg.prior_scale > 0  # der Standard braucht den Prior der Voreinstellung
    assert AgentConfig().dueling is False  # die Voreinstellung selbst bleibt die Basis
    assert set(STANDARD_SETTINGS) <= set(AgentConfig.__dataclass_fields__)


def test_standard_runs_on_an_own_env_and_is_reproducible():
    cfg = AgentConfig.standard(total_steps=400, learning_starts=32, batch_size=16, hidden=16, eval_points=2,
                               eval_episodes=1)
    a = UncertaintyDQN(Chain(), config=cfg, seed=1).learn()
    b = UncertaintyDQN(Chain(), config=cfg, seed=1).learn()
    assert len(a.eval_returns) == 2 and a.episode_returns
    assert a.episode_returns == b.episode_returns and a.sigma_mean == b.sigma_mean
    assert a.config["dueling"] is True


def test_runs_from_a_folder_with_only_probly_rl(tmp_path):
    for name in ("probly_rl", "probly_contrib"):  # probly_contrib nur, bis die Decider in probly sind (T8)
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    script = textwrap.dedent("""
        import sys
        sys.path.insert(0, sys.argv[1])
        import gymnasium as gym
        from probly_rl import AgentConfig, UncertaintyDQN
        from probly_rl.sb3 import WorldModelBonus
        cfg = AgentConfig.standard(total_steps=200, learning_starts=32, batch_size=16, hidden=16,
                                   eval_points=1, eval_episodes=1)
        r = UncertaintyDQN(gym.make("CartPole-v1"), config=cfg, seed=0).learn()
        env = WorldModelBonus(gym.make("CartPole-v1"), beta=0.05, warmup=10, seed=0)
        obs, _ = env.reset(seed=0)
        for _ in range(20):
            obs, reward, term, trunc, info = env.step(env.action_space.sample())
            if term or trunc:
                obs, _ = env.reset()
        print("ok", len(r.eval_returns))
    """)
    out = subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path)], cwd=tmp_path, capture_output=True,
                         text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok 1")
