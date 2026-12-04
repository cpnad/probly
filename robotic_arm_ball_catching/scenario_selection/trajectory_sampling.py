"""Seeded trajectory pool and matched-band curriculum sampling primitives."""
import numpy as np
from environment.ball_catching import BALL_RADIUS, CUP_RIM, CUP_INNER_HALF, G, HOME, WORKSPACE, sample_trajectory


def geometry(release):
    x, y, z, vx, vy, vz = release
    disc = vz * vz + 2 * G * (z - HOME[2] - BALL_RADIUS)
    if disc < 0:
        return None
    t = (vz + np.sqrt(disc)) / G
    if t <= 0:
        return None
    xy = np.array([x + vx * t, y + vy * t])
    return abs(np.arctan2(xy[1], xy[0])), np.linalg.norm(xy), np.hypot(vx, vy)


def feasible(release):
    """Broad free-flight workspace overlap test; no claim of actual catchability."""
    x, y, z, vx, vy, vz = release
    def crossing(height):
        disc = vz * vz + 2 * G * (z - height)
        return None if disc < 0 else (vz + np.sqrt(disc)) / G
    t0 = crossing(WORKSPACE[1][1] + CUP_RIM + BALL_RADIUS)
    t1 = crossing(WORKSPACE[1][0] + BALL_RADIUS)
    if t0 is None or t1 is None or t1 < 0:
        return False
    t0 = max(0., t0)
    p, v = np.array([x, y]), np.array([vx, vy])
    denom = v @ v
    tm = np.clip(-(p @ v) / denom, t0, t1) if denom else t0
    radii = [np.linalg.norm(p + t * v) for t in (t0, tm, t1)]
    return min(radii) <= WORKSPACE[0][1] + CUP_INNER_HALF + BALL_RADIUS and max(radii) >= WORKSPACE[0][0] - CUP_INNER_HALF - BALL_RADIUS


def make_pool(seed, size):
    """Reject trajectories whose descending flight misses a generous workspace envelope.

    This is a conservative geometric proxy, not a claim of dynamic feasibility.
    """
    rng = np.random.default_rng(seed)
    releases, angles = [], []
    rejected = 0
    while len(releases) < size:
        release = sample_trajectory(rng)
        info = geometry(release)
        if info is None or not feasible(release):
            rejected += 1
            continue
        releases.append(release)
        angles.append(info[0])
    releases, angles = np.asarray(releases), np.asarray(angles)
    edges = np.quantile(angles, [.25, .5, .75])
    bands = np.searchsorted(edges, angles, side='right')
    return releases, bands, edges, rejected


def select(group, bands, rng, score=None):
    """Return selected pool index, branch and candidate indices."""
    if group not in ('A', 'B', 'C'):
        raise ValueError(group)
    guided = group != 'A' and rng.random() < .5
    eligible = np.flatnonzero(bands == rng.choice(4, p=[.1, .15, .25, .5])) if guided else np.arange(len(bands))
    if len(eligible) == 0:
        raise ValueError('empty band')
    candidates = rng.choice(eligible, size=16, replace=True)
    branch = 'guided_uniform' if guided else 'ordinary'
    if guided and group == 'C' and rng.random() < .25:
        if score is None:
            raise ValueError('C requires a scoring callback')
        values = np.asarray(score(candidates))
        if values.shape != (16,) or not np.isfinite(values).all():
            raise ValueError('invalid uncertainty scores')
        # Random tie-breaking via a random secondary key.
        rank = np.lexsort((rng.random(16), values))
        chosen = int(rng.choice(rank[-4:]))
        branch = 'guided_uncertainty'
    else:
        chosen = int(rng.integers(16))
    return int(candidates[chosen]), branch, candidates
