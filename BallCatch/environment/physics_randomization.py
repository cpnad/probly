"""Independent physical-uncertainty variant of BallCatch.

Restitution is a nominal damping-ratio parameter: actual restitution depends on
MuJoCo's contact solver, impact speed and time step and should be calibrated.
"""
from dataclasses import asdict, dataclass

import numpy as np

from .ball_catching import BallCatch


@dataclass(frozen=True)
class Physics:
    friction: float = 0.8
    restitution: float = 0.20
    observation_noise: float = 0.0
    actuator_disturbance: float = 0.0

    def __post_init__(self):
        if not (0 < self.friction <= 5 and 0 <= self.restitution < 1
                and 0 <= self.observation_noise <= 1
                and 0 <= self.actuator_disturbance <= 30):
            raise ValueError('Invalid physical parameters')


def sample_physics(rng):
    return Physics(friction=rng.uniform(0.35, 1.25),
                   restitution=rng.uniform(0.10, 0.40),
                   observation_noise=rng.uniform(0.0, 0.012),
                   actuator_disturbance=rng.uniform(0.0, 0.6))


class RandomizedBallCatch(BallCatch):
    """Contact, sensor and actuator perturbations sampled once per episode."""

    def __init__(self, cup_geometry="legacy"):
        super().__init__(cup_geometry)
        self.physics = Physics()
        self._noise_rng = np.random.default_rng()
        self._actuator_rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        # Independent streams prevent sensor draws from changing trajectories or physics.
        seeds = np.random.SeedSequence(seed).spawn(3)
        physics_rng = np.random.default_rng(seeds[0])
        self._noise_rng = np.random.default_rng(seeds[1])
        self._actuator_rng = np.random.default_rng(seeds[2])
        supplied = options.pop('physics', None)
        self.physics = (sample_physics(physics_rng) if supplied is None else
                        supplied if isinstance(supplied, Physics) else Physics(**supplied))
        p = self.physics
        # All contacting geoms receive the same setting, avoiding MuJoCo's
        # contact-pair mixing masking one of the values.
        contact_geoms = [self.ball_geom, self.ground, *self.cup_geoms]
        self.model.geom_friction[contact_geoms, 0] = p.friction
        # Empirical calibration: vertical 1 m drop onto the ground at dt=.002.
        # Contact geometry and velocity change the effective coefficient.
        restitution_grid = [0.043, 0.070, 0.105, 0.138, 0.177, 0.222, 0.277, 0.335, 0.450, 0.862, 1.862]
        damping_grid = [2.0, 1.5, 1.2, 1.0, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25]
        damping_ratio = np.interp(p.restitution, restitution_grid, damping_grid)
        self.model.geom_solref[contact_geoms] = [0.005, damping_ratio]
        return super().reset(seed=seed, options=options)

    def _observation(self):
        obs = super()._observation()
        if self.physics.observation_noise:
            obs = obs + self._noise_rng.normal(0, self.physics.observation_noise, obs.shape).astype(np.float32)
        return obs

    def step(self, action):
        self.data.qfrc_applied[:4] = self._actuator_rng.normal(
            0, self.physics.actuator_disturbance, 4)
        observation, reward, terminated, truncated, info = super().step(action)
        info['physics'] = asdict(self.physics)
        return observation, reward, terminated, truncated, info
