"""Self-check: ``python -m probly_rl`` trains the recommended agent briefly and reports whether everything works.

Runs in about half a minute on a laptop CPU. It checks the installation (probly, torch, gymnasium, the action
deciders), one short training run on CartPole with the standard setting, saving and loading, and, if
stable-baselines3 is installed, the world-model bonus wrapper.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path


def main() -> None:
    """Run the self-check and print one line per step."""
    start = time.perf_counter()
    import gymnasium as gym  # noqa: PLC0415

    from probly_rl import AgentConfig, UncertaintyDQN  # noqa: PLC0415

    print("probly_rl self-check")
    cfg = AgentConfig.standard(total_steps=3_000, eval_points=3, eval_episodes=2)
    agent = UncertaintyDQN(gym.make("CartPole-v1"), eval_env=gym.make("CartPole-v1"), config=cfg, seed=0)
    result = agent.learn()
    print(f"  training on CartPole-v1 ({cfg.total_steps} steps): ok, greedy returns {result.eval_returns}")
    obs, _ = gym.make("CartPole-v1").reset(seed=1)
    action, _ = agent.predict(obs)
    print(f"  predict: ok, action {action}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "agent.pt"
        agent.save(path)
        UncertaintyDQN.load(path, gym.make("CartPole-v1"))
    print("  save and load: ok")
    try:
        from probly_rl.sb3 import WorldModelBonus  # noqa: PLC0415
    except ImportError:
        print("  stable-baselines3 not installed: skipped the world-model bonus (pip install stable-baselines3)")
    else:
        env = WorldModelBonus(gym.make("CartPole-v1"), beta=0.05, warmup=50, train_every=50, seed=0)
        env.reset(seed=0)
        bonuses = []
        for _ in range(300):
            _, _, term, trunc, info = env.step(env.action_space.sample())
            bonuses.append(info["bonus"])
            if term or trunc:
                env.reset()
        late = bonuses[100:]
        print(f"  world-model bonus: ok, bonus > 0 in {sum(b > 0 for b in late)} of {len(late)} steps after warm-up")
    print(f"probly_rl works ({time.perf_counter() - start:.0f} s).")


if __name__ == "__main__":
    main()
