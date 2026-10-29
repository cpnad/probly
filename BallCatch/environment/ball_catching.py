"""A free-flying ball and an upright cup commanded in cylindrical coordinates."""

from math import acos, atan2, cos, pi, sin, sqrt
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

G = 9.81
FRAMES = 20
RETENTION_FRAMES = 100
BALL_RADIUS = 0.018
CUP_INNER_HALF = 0.074
CUP_RIM = 0.082
WORKSPACE = ((0.33, 0.545), (0.30, 0.64))  # radius and cup floor height, metres
HOME = (0.0, 0.42, 0.455)
ACTIONS = (
    "clockwise",
    "counterclockwise",
    "extend",
    "retract",
    "raise",
    "lower",
    "stay",
)
DELTAS = np.array(
    [
        (-0.19, 0, 0),
        (0.19, 0, 0),
        (0, 0.029, 0),
        (0, -0.029, 0),
        (0, 0, 0.037),
        (0, 0, -0.037),
        (0, 0, 0),
    ]
)
CONDITIONS = ("standard", "challenge")


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def joint_targets(yaw, radius, height):
    """Elbow-positive IK with wrist pitch cancelling shoulder plus elbow pitch."""
    radius -= 0.095  # shoulder offset from the yaw axis
    dz = height - 0.435  # shoulder height plus upright wrist riser
    upper, forearm = 0.29, 0.26
    elbow = acos((radius**2 + dz**2 - upper**2 - forearm**2) / (2 * upper * forearm))
    shoulder = atan2(dz, radius) - atan2(
        forearm * sin(elbow), upper + forearm * cos(elbow)
    )
    return yaw, shoulder, elbow, -shoulder - elbow


def sample_trajectory(rng, condition="standard"):
    """Sample free flight through the workspace, including passes near its vertical edges."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown catch condition {condition!r}")
    challenge = condition == "challenge"
    angle = rng.uniform(-pi, pi)
    radial = np.array([cos(angle), sin(angle)])
    tangent = np.array([-radial[1], radial[0]])
    speed = rng.uniform(0.62, 1.16) if challenge else rng.uniform(0.19, 0.64)
    edge_pass = rng.random() < (0.65 if challenge else 0.38)
    if edge_pass:
        high = bool(rng.integers(2))
        z = rng.uniform(0.58, 0.64) if high else rng.uniform(0.30, 0.36)
        radius = rng.uniform(0.525, 0.562) if challenge else rng.uniform(0.525, 0.549)
        heading = (0 if high else pi) + rng.uniform(-0.55, 0.55)
        if not challenge:
            speed = rng.uniform(0.62, 0.90)
    else:
        z = rng.uniform(0.32, 0.62)
        radius = rng.uniform(0.34, 0.55)
        heading = rng.uniform(-pi, pi)
    velocity = speed * (cos(heading) * radial + sin(heading) * tangent)
    release_z = rng.uniform(1.30, 1.85)
    vz = rng.uniform(0.65, 1.45) if challenge else rng.uniform(1.7, 2.35)
    flight = (vz + sqrt(vz**2 + 2 * G * (release_z - z - BALL_RADIUS))) / G
    # The crossing point is used only to generate initial conditions.
    release_xy = radius * radial - flight * velocity
    return np.array([*release_xy, release_z, *velocity, vz])


# Cup geometry variants. "legacy" is arm.xml unchanged: the wrist capsule's end cap reaches
# 0.02 m above the cup floor and forms a dome inside the cup. "fixed" ends the capsule 5 mm below
# the top of the cup floor, inside the floor box, so the ball cannot touch it (foundation audit
# 20261218-205619, fix 2; Step 3 setting). "fixed_045" is the Step 2 variant (cap flush with the
# floor top), kept so the Step 2 smoke runs stay reproducible. The default stays "legacy".
CUP_GEOMETRIES = ("legacy", "fixed", "fixed_045")
LEGACY_WRIST = 'fromto="0 0 0 0 0 .065" size=".02"'
WRIST_VARIANTS = {
    "fixed": 'fromto="0 0 0 0 0 .040" size=".02"',
    "fixed_045": 'fromto="0 0 0 0 0 .045" size=".02"',
}


def load_model(cup_geometry="legacy"):
    """MuJoCo model of the arm; ``cup_geometry`` selects a variant from CUP_GEOMETRIES."""
    path = Path(__file__).with_name("arm.xml")
    if cup_geometry == "legacy":
        return mujoco.MjModel.from_xml_path(str(path))
    if cup_geometry in WRIST_VARIANTS:
        xml = path.read_text()
        if xml.count(LEGACY_WRIST) != 1:
            raise RuntimeError("arm.xml no longer contains the legacy wrist capsule exactly once")
        return mujoco.MjModel.from_xml_string(xml.replace(LEGACY_WRIST, WRIST_VARIANTS[cup_geometry]))
    raise ValueError(f"Unknown cup geometry {cup_geometry!r}; expected one of {CUP_GEOMETRIES}")


class BallCatch(gym.Env):
    def __init__(self, cup_geometry="legacy"):
        self.cup_geometry = cup_geometry
        self.model = load_model(cup_geometry)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.cup = self.data.body("cup")
        self.ball = self.data.body("ball")
        self.ball_dof = self.model.joint("ball_free").dofadr.item()
        self.ball_qpos = self.model.joint("ball_free").qposadr.item()
        self.ball_geom = self.model.geom("ball").id
        self.bottom = self.model.geom("bottom").id
        self.ground = self.model.geom("ground").id
        self.cup_geoms = {
            self.model.geom(name).id
            for name in ("bottom", "left", "right", "front", "back")
        }
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (30,), np.float32)

    @property
    def ball_velocity(self):
        return self.data.qvel[self.ball_dof : self.ball_dof + 3]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        release = options.get("release")
        if release is None:
            release = sample_trajectory(
                self.np_random, options.get("condition", "standard")
            )
        release = np.asarray(release, dtype=float)
        if (
            release.shape != (6,)
            or not np.isfinite(release).all()
            or release[2] <= 0.75
        ):
            raise ValueError(
                "Expected finite ball xyz and xyz velocity above the workspace"
            )
        mujoco.mj_resetData(self.model, self.data)
        self.command = np.array(HOME)
        self.data.qpos[:4] = self.data.ctrl[:] = joint_targets(*self.command)
        self.data.qpos[self.ball_qpos : self.ball_qpos + 3] = release[:3]
        self.ball_velocity[:] = release[3:]
        self.steps = self.held = 0
        self.intercepted = self.caught = False
        mujoco.mj_forward(self.model, self.data)
        self.distance = self._flight_distance()
        self.min_distance = self.distance
        return self._observation(), self._info()

    def _observation(self):
        cup = self.cup.xpos
        ball = self.ball.xpos
        yaw = self.data.qpos[0]
        command_yaw, radius, height = self.command
        dx, dy = ball[:2] - cup[:2]
        vx, vy, vz = self.ball_velocity
        c, s = cos(command_yaw), sin(command_yaw)
        relative_angle = atan2(ball[1], ball[0]) - command_yaw
        return np.array(
            [
                *ball[:2],
                ball[2] / 2,
                vx,
                vy,
                vz / 5,
                *cup / 0.5,
                sin(yaw),
                cos(yaw),
                self.data.qvel[0] / 5,
                *self.data.qpos[1:4] / 2,
                *self.data.qvel[1:3] / 5,
                s,
                c,
                radius / 0.5,
                height / 0.5,
                (c * dx + s * dy) / 0.5,
                (-s * dx + c * dy) / 0.5,
                c * vx + s * vy,
                -s * vx + c * vy,
                (ball[2] - cup[2]) / 2,
                sin(relative_angle),
                cos(relative_angle),
                self.held / RETENTION_FRAMES,
                float(self.intercepted),
            ],
            dtype=np.float32,
        )

    def _flight_distance(self):
        # From the live trajectory, measure horizontal error at the cup's current
        # capture height. After the ball passes the floor, use the actual separation.
        x, y, z = self.ball.xpos - self.cup.xpos
        dz = z - BALL_RADIUS
        if dz > 0.0 and not self.intercepted:
            vx, vy, vz = self.ball_velocity
            t = (vz + sqrt(vz * vz + 2 * G * dz)) / G
            return sqrt((x + vx * t) ** 2 + (y + vy * t) ** 2)
        return sqrt(x * x + y * y + dz * dz)

    def _info(self):
        return {
            "caught": self.caught,
            "intercepted": self.intercepted,
            "min_distance": float(self.min_distance),
            "retention_s": self.held * self.dt,
            "cup_xyz": self.cup.xpos.copy(),
            "ball_xyz": self.ball.xpos.copy(),
        }

    def _check_contact(self):
        floor = ground = False
        for contact in self.data.contact:
            if self.ball_geom in (contact.geom1, contact.geom2):
                other = (
                    contact.geom2 if contact.geom1 == self.ball_geom else contact.geom1
                )
                self.intercepted |= other in self.cup_geoms
                floor |= other == self.bottom
                ground |= other == self.ground
        if self.intercepted:
            local = self.cup.xmat.reshape(3, 3).T @ (self.ball.xpos - self.cup.xpos)
            inside = (
                max(abs(local[0]), abs(local[1]))
                <= CUP_INNER_HALF - BALL_RADIUS + 0.002
            )
            inside &= 0.014 <= local[2] <= CUP_RIM - BALL_RADIUS
            self.held = self.held + 1 if inside else 0
            self.caught = bool(floor and self.held >= RETENTION_FRAMES)
        return ground

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action!r}")
        self.command += DELTAS[action]
        # Keep MuJoCo's unlimited hinge and its servo target in the same angular chart.
        turn = self.command[0] - wrap(self.command[0])
        self.command[0] -= turn
        self.data.qpos[0] -= turn
        for axis, limits in enumerate(WORKSPACE, start=1):
            self.command[axis] = min(max(self.command[axis], limits[0]), limits[1])
        yaw, shoulder, elbow, _ = joint_targets(*self.command)
        self.data.ctrl[:3] = yaw, shoulder, elbow

        was_intercepted = self.intercepted
        for _ in range(FRAMES):
            # Upright wrist setpoint uses live arm angles only, including while moving.
            self.data.ctrl[3] = -self.data.qpos[1] - self.data.qpos[2]
            mujoco.mj_step(self.model, self.data)
            missed = self._check_contact()
            if self.caught or missed:
                break
        mujoco.mj_kinematics(self.model, self.data)

        distance = self._flight_distance()
        self.min_distance = min(self.min_distance, distance)
        reward = 10 * (self.distance - distance) - 0.4 * distance
        reward += float(self.intercepted and not was_intercepted) + 6 * self.caught
        self.distance = distance
        self.steps += 1
        terminated = bool(self.caught or missed)
        return (
            self._observation(),
            float(reward),
            terminated,
            self.steps >= 47 and not terminated,
            self._info(),
        )
