"""Train PPO for a three-blue versus three-grey curling-style task.

Keep beside three_vs_three_env.py and slide_stop_demo.py.
python train_three_vs_three.py train --steps 3000
python train_three_vs_three.py watch --model models_3v3/latest.zip --episodes 3
python train_three_vs_three.py compare --model models_3v3/final.zip --episodes 20

One RL step is ONE complete shot, not one physics tick. Three shots form an
 episode. Only final layout earns reward. The robot's approach and joint
 control are scripted; PPO learns shot angle and speed. No Probly is included.
Observations contain board positions and past actions/results, never hidden
friction or restitution. History enables adaptation without a friction label.
"""
import argparse
import contextlib
import csv
import io
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import pybullet as p
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from three_vs_three_env import ThreeVsThreeEnv, DT, TARGET

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models_3v3"


class ControlledSimulation(ThreeVsThreeEnv):
    def begin_shot(self):
        # Pause at a decision boundary instead of choosing a baseline action.
        self.waiting = True

    def choose_action(self, observation):
        return self.external_action

    def launch(self, angle, speed):
        self.external_action = (angle, speed)
        self.waiting = False
        super().begin_shot()


class ShotEnv(gym.Env):
    """Single-client environment. Do not put multiple instances in DummyVecEnv.

    PyBullet calls in the original demo use the default connection. Parallel
    environments must therefore run in separate processes.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, gui=False):
        super().__init__()
        self.gui = gui
        self.sim = None
        self.history = np.zeros((3, 5), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(39,), dtype=np.float32)

    def observation(self):
        positions = np.zeros((6, 3), dtype=np.float32)
        present = np.zeros(3, dtype=np.float32)
        for i, body in enumerate(self.sim.pucks):
            positions[i] = p.getBasePositionAndOrientation(body)[0]
            present[i] = 1
        for j, body in enumerate(self.sim.opponents):
            positions[3 + j] = p.getBasePositionAndOrientation(body)[0]
        return np.concatenate((positions.ravel(), present,
            [min(self.sim.shot_number, 3) / 3], self.history.ravel(), TARGET)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        with contextlib.redirect_stdout(io.StringIO()):
            if self.sim is None:
                self.sim = ControlledSimulation(gui=self.gui, seed=episode_seed)
            else:
                self.sim.rng = np.random.default_rng(episode_seed)
                self.sim.reset()
        self.history.fill(0)
        self.finished = False
        return self.observation(), {}

    def step(self, action):
        if self.finished:
            raise RuntimeError('Reset the environment before another shot.')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Action must contain two finite numbers.')
        action = np.clip(action, -1, 1)
        angle, speed = float(action[0] * 16), float(0.75 + action[1] * 0.20)
        index = self.sim.shot_number - 1
        launched_body = self.sim.puck
        if self.gui:
            print(f'Shot {index + 1}: angle={angle:+.1f} deg, speed={speed:.3f} m/s', flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.sim.launch(angle, speed)
            while not self.sim.done and not self.sim.waiting:
                start = time.perf_counter()
                if self.gui:
                    if not p.isConnected(self.sim.client):
                        raise KeyboardInterrupt
                    keys = p.getKeyboardEvents()
                    if keys.get(27, 0) & p.KEY_WAS_TRIGGERED:
                        raise KeyboardInterrupt
                self.sim.step()
                if self.gui:
                    time.sleep(max(0, DT - (time.perf_counter() - start)))
        pos = p.getBasePositionAndOrientation(launched_body)[0]
        release = self.sim.shots[index]['release_speed'] if len(self.sim.shots) > index else 0
        self.history[index] = [*action, release, pos[0], pos[1]]
        self.finished = self.sim.done
        reward = float(self.sim.reward) if self.finished else 0.0
        # Terminal data is for logging only; hidden parameters are not returned.
        info = {}
        if self.finished:
            info = dict(final_reward=reward, reason=self.sim.result['reason'],
                valid_shots=sum(s['valid'] for s in self.sim.shots),
                collision_pairs=self.sim.result['collision_pairs'])
        return self.observation(), reward, self.finished, False, info

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None


class SaveProgress(BaseCallback):
    def __init__(self, directory, every):
        super().__init__()
        self.directory, self.every = directory, every

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            path = self.directory / f'checkpoint_{self.num_timesteps}'
            self.model.save(path)
            self.model.save(self.directory / 'latest')
            print(f'Saved checkpoint: {path}.zip', flush=True)
        return True


def train(args):
    directory = MODEL_DIR
    directory.mkdir(exist_ok=True)
    env = Monitor(ShotEnv(), filename=str(directory / f'train_{int(time.time())}'))
    model = None
    try:
        model = PPO('MlpPolicy', env, seed=args.seed, device='cpu', verbose=1,
            n_steps=96, batch_size=48, n_epochs=10, gamma=1.0,
            learning_rate=0.0003, ent_coef=0.01,
            policy_kwargs={'net_arch': [64, 64]})
        print('Training without animation. One step = one shot; about 3 steps = one episode.')
        print('Training budget rounds up to full 96-step batches. Ctrl+C saves an interrupted model.')
        model.learn(total_timesteps=args.steps,
                    callback=SaveProgress(directory, args.save_every))
        model.save(directory / 'final')
        print(f'Training finished: {directory / "final.zip"}')
    except KeyboardInterrupt:
        if model is not None:
            model.save(directory / 'interrupted')
            print('Interrupted model saved. It may still be poorly trained.')
    finally:
        if model is not None:
            model.save(directory / 'latest')
        env.close()


def evaluate(args, gui):
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    model = PPO.load(model_path, device='cpu')
    policies = ['rl'] if gui else ['preset', 'random', 'rl']
    rows = []
    for policy in policies:
        env = ShotEnv(gui=gui)
        try:
            for episode in range(args.episodes):
                # Identical episode seeds give all policies identical hidden
                # parameters. Baseline randomness uses a separate generator.
                seed = args.seed + episode
                rng = np.random.default_rng(seed + 500000)
                observation, _ = env.reset(seed=seed)
                done, shot = False, 0
                while not done:
                    if policy == 'rl':
                        action, _ = model.predict(observation, deterministic=True)
                    elif policy == 'random':
                        action = rng.uniform(-1, 1, 2)
                    else:
                        angle, speed = [(0, .92), (-10, .74), (10, .74)][shot]
                        action = [angle / 16, (speed - .75) / .20]
                    observation, reward, done, _, info = env.step(action)
                    shot += 1
                row = dict(policy=policy, seed=seed, **info)
                rows.append(row)
                print(f'{policy.upper()} | episode {episode+1} | FINAL REWARD {reward:+.0f} | '
                      f'{info["reason"]} | valid shots {info["valid_shots"]}/3', flush=True)
                if gui:
                    until = time.perf_counter() + 3
                    while time.perf_counter() < until:
                        if not p.isConnected(env.sim.client):
                            raise KeyboardInterrupt
                        if p.getKeyboardEvents().get(27, 0) & p.KEY_WAS_TRIGGERED:
                            raise KeyboardInterrupt
                        time.sleep(.02)
        finally:
            env.close()
    if not gui:
        output = MODEL_DIR / f'comparison_{int(time.time())}.csv'
        output.parent.mkdir(exist_ok=True)
        with output.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print('\nMean final reward (higher is better):')
        for policy in policies:
            rewards = [r['final_reward'] for r in rows if r['policy'] == policy]
            print(f'{policy:8s} mean={np.mean(rewards):.4f}, std={np.std(rewards):.4f}')
        print(f'Per-episode results: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'watch', 'compare'])
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--save-every', type=int, default=300)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--model', default='models_3v3/latest.zip')
    args = parser.parse_args()
    if min(args.steps, args.save_every, args.episodes) < 1:
        parser.error('Counts must be positive.')
    if args.seed is None:
        args.seed = 7 if args.mode == 'train' else 10000
    try:
        if args.mode == 'train':
            train(args)
        else:
            evaluate(args, gui=args.mode == 'watch')
    except KeyboardInterrupt:
        print('Stopped.')


if __name__ == '__main__':
    main()
