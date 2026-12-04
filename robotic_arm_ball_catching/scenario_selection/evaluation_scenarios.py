"""Deterministic paired held-out scenario generation."""
import numpy as np
from environment.ball_catching import sample_trajectory
from environment.physics_randomization import Physics, sample_physics

def scenarios(n, seed):
    rng = np.random.default_rng(seed)
    result = []
    for condition in ('nominal','familiar','unseen'):
        for i in range(n):
            release = sample_trajectory(rng, 'standard' if i % 2 == 0 else 'challenge')
            if condition == 'nominal': physics = Physics()
            elif condition == 'familiar': physics = sample_physics(rng)
            else: physics = Physics(friction=rng.uniform(1.35,1.8), restitution=rng.uniform(.45,.6), observation_noise=rng.uniform(.015,.025), actuator_disturbance=rng.uniform(.7,1.0))
            result.append((condition, i, release, physics, int(rng.integers(0,2**31))))
    return result
