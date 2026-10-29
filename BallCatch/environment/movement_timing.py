"""Movement-aware releases for the separate BallCatch360 timing condition."""

import numpy as np
from gymnasium.utils import seeding

from environment.ball_catching import BALL_RADIUS, G, HOME, sample_trajectory, wrap
from environment.physics_randomization import RandomizedBallCatch

REFERENCE_Z = HOME[2] + BALL_RADIUS
MIN_RELEASE_Z = np.nextafter(0.75, np.inf)


def crossing_time(release, height=REFERENCE_Z):
    """Return the descending free-flight crossing time at a given elevation.

    Args:
        release: Ball position and velocity at launch, in SI units.
        height: World elevation of the ball center, in meters.

    Returns:
        Time after launch in seconds.
    """
    discriminant = release[5] ** 2 + 2 * G * (release[2] - height)
    return (release[5] + np.sqrt(discriminant)) / G


def adjusted_release(release):
    """Delay interception while preserving its location and horizontal velocity.

    Args:
        release: Original six-component ball position and velocity.

    Returns:
        A new six-component launch accepted by BallCatch360.
    """
    release = np.asarray(release, dtype=float)
    if release.shape != (6,) or not np.isfinite(release).all() or release[2] < MIN_RELEASE_Z:
        raise ValueError("Expected finite ball xyz and xyz velocity above the workspace")
    original_time = crossing_time(release)
    crossing_xy = release[:2] + release[3:5] * original_time
    theta = abs(wrap(np.arctan2(crossing_xy[1], crossing_xy[0]) - HOME[0]))
    extra = 0.20 * theta / np.pi
    new_time = original_time + extra

    result = release.copy()
    result[:2] -= release[3:5] * extra
    ideal_z = release[2] - release[5] * extra - 0.5 * G * extra**2
    result[2] = max(ideal_z, MIN_RELEASE_Z)
    result[5] = release[5] + G * extra - (result[2] - ideal_z) / new_time
    return result


class TimingAdjustedBallCatch(RandomizedBallCatch):
    """Apply the movement-aware release to every reset in this condition."""

    def reset(self, *, seed=None, options=None):
        """Reset with the adjusted launch and the standard observation contract.

        Args:
            seed: Optional episode seed.
            options: Base reset options, with any supplied release in original coordinates.

        Returns:
            The initial observation and episode info.
        """
        options = dict(options or {})
        release = options.get("release")
        seeded_rng = None
        if release is None:
            if seed is not None:
                seeded_rng, _ = seeding.np_random(seed)
            rng = self.np_random if seeded_rng is None else seeded_rng
            release = sample_trajectory(rng, options.get("condition", "standard"))
        options["release"] = adjusted_release(release)
        result = super().reset(seed=seed, options=options)
        if seeded_rng is not None:
            # Base reset reseeds the launch generator. Keep the draw already consumed.
            self.np_random.bit_generator.state = seeded_rng.bit_generator.state
        return result
