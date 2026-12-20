"""Shared simulation code for the BallCatch side-by-side demo.

One ``Robot`` = one trained ensemble + its own, separate MuJoCo simulation. It acts exactly as in the
replication's test stage: greedy on the members' mean Q (``evaluation.episode_rollout.member_q_values``
plus argmax of the mean), environment ``TimingAdjustedBallCatch`` with the "fixed" cup geometry,
reset with the throw's release, physics and episode seed, horizon 47, one torch thread.

The BallCatch code is imported read-only from the repository; no bytecode is written there.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the repository

from demo_paths import (  # noqa: E402
    ARMS,
    EXPECTED_OUTCOMES,
    REPO_BALLCATCH,
    SEED,
    TEST_SET,
    TEST_SET_SHA256,
    model_path,
)

sys.path.insert(0, str(REPO_BALLCATCH))

from environment import ball_catching as bc  # noqa: E402
from environment.movement_timing import TimingAdjustedBallCatch  # noqa: E402
from environment.physics_randomization import Physics  # noqa: E402
from evaluation.episode_rollout import member_q_values  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from setup.training_environment import HORIZON  # noqa: E402
import torch  # noqa: E402
from ucb_ensemble_agent.agent_variants import (
    ARMS as AGENT_ARMS,
    build_members,
)

torch.set_num_threads(1)  # as in the replication
GEOMETRY = "fixed"  # as in run_replication.GEOMETRY
HERE = Path(__file__).resolve().parent
THROWS_FILE = HERE / "throws.json"


def load_throws() -> list[dict]:
    """The 6 fixed demo throws, each merged with its full test-set row (release, physics, seed)."""
    raw = TEST_SET.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SET_SHA256:
        raise SystemExit("test set changed")
    by_id = {r["scenario"]: r for r in json.loads(raw)}
    picked = json.loads(THROWS_FILE.read_text())["throws"]
    return [{**by_id[t["scenario"]], **t} for t in picked]


def expected_outcomes(arm: str) -> dict[str, dict]:
    """Expected test-stage outcome (``caught``, ``steps``, ``return``) of this arm on each demo throw, by scenario id."""
    throws = json.loads(EXPECTED_OUTCOMES.read_text())["throws"]
    return {t["scenario"]: t[arm] for t in throws}


def load_members(arm: str) -> torch.nn.ModuleList:
    """Final 150k ensemble of ``arm`` for seed 630001, refused unless its sha256 is the frozen one."""
    path = model_path(arm)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARMS[arm]["sha256"]:
        raise SystemExit(f"final model of arm {arm} does not match its frozen sha256")
    members = build_members(AGENT_ARMS[arm], SEED)
    members.load_state_dict(torch.load(path, weights_only=True))
    return members


def titled_model(title: str) -> mujoco.MjModel:
    """Same model as ``load_model("fixed")`` but with the MJCF model name set to ``title``.

    The MuJoCo viewer shows the model name in its window title; the name has no effect on physics.
    """
    xml = Path(bc.__file__).with_name("arm.xml").read_text()
    if xml.count(bc.LEGACY_WRIST) != 1 or xml.count('model="BallCatch360"') != 1:
        raise RuntimeError("arm.xml changed")
    xml = xml.replace(bc.LEGACY_WRIST, bc.WRIST_VARIANTS[GEOMETRY]).replace('model="BallCatch360"', f'model="{title}"')
    return mujoco.MjModel.from_xml_string(xml)


class DemoEnv(TimingAdjustedBallCatch):
    """The test environment, plus a read-only hook called after every physics frame (for display)."""

    def __init__(self, title: str | None = None, on_frame: Callable[[], None] | None = None) -> None:
        original = bc.load_model
        if title is not None:
            bc.load_model = lambda cup_geometry: titled_model(title)
        try:
            super().__init__(cup_geometry=GEOMETRY)
        finally:
            bc.load_model = original
        self.on_frame = on_frame

    def _check_contact(self):
        ground = super()._check_contact()
        if self.on_frame is not None:
            self.on_frame()
        return ground


class Robot:
    """One trained robot in its own simulation, acting greedily on the mean Q."""

    def __init__(self, arm: str, title: str | None = None, on_frame: Callable[[], None] | None = None) -> None:
        self.arm = arm
        self.members = load_members(arm)
        self.env = DemoEnv(title=title, on_frame=on_frame)
        self.done = True

    def reset(self, throw: dict) -> None:
        options = {"release": throw["release"], "physics": Physics(**throw["physics"])}
        self.obs = self.env.reset(seed=throw["seed"], options=options)[0]
        self.rewards: list[float] = []
        self.info: dict = {}
        self.done = False

    def step(self) -> None:
        """One decision (20 physics frames), exactly as ``rollout_ensemble`` does it."""
        q = member_q_values(self.members, self.obs)
        action = int(q.mean(dim=0).argmax())
        self.obs, reward, terminated, truncated, self.info = self.env.step(action)
        self.rewards.append(float(reward))
        self.done = bool(terminated or truncated or len(self.rewards) >= HORIZON)

    def result(self) -> dict:
        return {
            "caught": bool(self.info["caught"]),
            "steps": int(self.env.steps),
            "return": float(np.asarray(self.rewards).sum()),
        }
