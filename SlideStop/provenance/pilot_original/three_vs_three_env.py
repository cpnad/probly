"""Three-versus-three curling-style robot sliding environment.

Keep this file beside slide_stop_demo.py. Dependencies: numpy, pybullet.
Run: python three_vs_three_env.py --once
Random baseline: python three_vs_three_env.py --policy random
Physics check: python three_vs_three_env.py --headless --episodes 5 --seed 7
Keys: SPACE pause, R restart episode, ESC exit.

Three grey pucks start at random, observed positions near the target. Three
blue pucks are launched one by one. All pucks remain on the table and collide.
After the last shot, only pucks closer to the centre than the nearest opposing
puck score, as in curling. Blue points minus grey points give reward [-3, 3].
Friction and puck-puck restitution are fixed and known in this version.

Angles are degrees from forward (+Y), positive toward +X. An action specifies
direction and commanded tool speed, not an injected puck velocity. A scripted
robot positioning routine moves behind each new puck. Contact and free sliding
are simulated by PyBullet. Later RL can replace choose_action(observation).
"""
import argparse
import contextlib
import io
import math
import time

import numpy as np
import pybullet as p

from slide_stop_demo import (
    SlideStopDemo, DT, START, TARGET, TOOL_RADIUS, TOOL_STOP_Y, RELEASE_LINE_Y,
)


class ThreeVsThreeEnv(SlideStopDemo):
    def __init__(self, gui=True, seed=None, policy='preset'):
        self.policy = policy
        super().__init__(gui=gui, seed=seed)

    def reset(self):
        # Reuse the original table, robot, physical tool and target graphics.
        with contextlib.redirect_stdout(io.StringIO()):
            super().reset()
        self._surface_friction = 0.05
        self._pair_restitution = 0.35
        self.pucks = [self.puck]
        p.changeVisualShape(self.puck, -1, rgbaColor=[0.04, 0.60, 0.95, 1])
        self.opponents = [self.make_puck([*xy, 0.013], [0.48, 0.48, 0.52, 1])
                          for xy in self.sample_opponents()]
        self.configure_puck(self.puck)
        self.shots = []
        self.collision_pairs = set()
        self.invalid = set()
        self.shot_number = 1
        self.preparing = False
        self.prepare_time = 0.0
        self.begin_shot()
        print(f'\nEPISODE {self.trial} | THREE SHOTS | {self.policy.upper()} baseline')
        print('Grey puck positions are random and observed; physics parameters are fixed.', flush=True)

    def sample_opponents(self):
        """Place three separated pucks around the target, away from launch."""
        points = []
        while len(points) < 3:
            candidate = np.array([self.rng.uniform(0.37, 0.73),
                                  self.rng.uniform(0.27, 0.61)])
            if all(np.linalg.norm(candidate - old) >= 0.105 for old in points):
                points.append(candidate)
        return points

    def configure_puck(self, body):
        # Bullet multiplies contact restitution values. Equal square roots
        # give the sampled restitution for any puck-puck contact pair.
        p.changeDynamics(body, -1, lateralFriction=self._surface_friction,
            restitution=math.sqrt(self._pair_restitution), linearDamping=0,
            angularDamping=0, rollingFriction=0.001, spinningFriction=0.002)

    def make_puck(self, position, color):
        shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.045, height=0.025)
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.045,
                                     length=0.025, rgbaColor=color)
        body = p.createMultiBody(0.15, shape, visual, position)
        self.configure_puck(body)
        return body

    def observation(self):
        """Public board state for a future policy; excludes hidden parameters."""
        bodies = self.pucks + self.opponents
        return dict(shot=self.shot_number, target=TARGET.copy(),
            positions=np.array([p.getBasePositionAndOrientation(b)[0] for b in bodies]),
            velocities=np.array([p.getBaseVelocity(b)[0] for b in bodies]))

    def choose_action(self, observation):
        """Demonstration baselines, not learned strategies or optimal actions."""
        if self.policy == 'random':
            return float(self.rng.uniform(-16, 16)), float(self.rng.uniform(0.55, 0.95))
        # First attempt clears the centre; next attempts approach either side.
        return [(0.0, 0.92), (-10.0, 0.74), (10.0, 0.74)][observation['shot'] - 1]

    def begin_shot(self):
        self.angle, self.push_speed = self.choose_action(self.observation())
        radians = math.radians(self.angle)
        self.direction = np.array([math.sin(radians), math.cos(radians)])
        self.behind = START[:2] - 0.075 * self.direction
        self.phase = 'POSITION TOOL'
        self.elapsed = self.phase_time = self.still_time = 0.0
        self.contact_seen = self.released = self.violation = False
        self.separation_ticks = 0
        self.last_contact_velocity = self.last_contact_position = None
        self.release_velocity = self.release_position = None
        print(f'Shot {self.shot_number}/3: angle={self.angle:+.1f} deg, '
              f'commanded speed={self.push_speed:.2f} m/s', flush=True)

    def move_toward(self, target, speed):
        delta = np.asarray(target) - self.command
        distance = np.linalg.norm(delta)
        self.command += delta * min(1.0, speed * DT / max(distance, 1e-12))
        return distance < 0.002

    def all_settled(self):
        for body in self.pucks + self.opponents:
            velocity, angular = p.getBaseVelocity(body)
            # Small contact-solver rocking is not ongoing travel. Require
            # low centre speed and low rim speed continuously for 0.6 seconds.
            if np.linalg.norm(velocity) > 0.008 or 0.045 * np.linalg.norm(angular) > 0.01:
                return False
        return True

    def record_collisions(self):
        bodies = self.pucks + self.opponents
        for i, body in enumerate(bodies):
            for other in bodies[i + 1:]:
                if any(c[9] > 1e-5 for c in p.getContactPoints(body, other)):
                    self.collision_pairs.add(tuple(sorted((body, other))))

    def step(self):
        """Advance one physics tick; the action is selected once per shot."""
        if self.done:
            return
        if self.preparing:
            self.prepare_time += DT
            ready = self.move_toward([START[0], START[1] - 0.10, 0.22], 0.4)
            self.drive()
            p.stepSimulation()
            self.record_collisions()
            if ready and self.prepare_time > 1.0 and self.all_settled():
                # Never remove or relocate a previously launched puck.
                occupied = any(np.linalg.norm(np.array(p.getBasePositionAndOrientation(b)[0])[:2]
                    - START[:2]) < 0.10 for b in self.pucks + self.opponents)
                if occupied:
                    self.finish_episode('LAUNCH AREA BLOCKED')
                    return
                self.puck = self.make_puck(START, [0.04, 0.60, 0.95, 1])
                self.pucks.append(self.puck)
                self.preparing = False
                self.begin_shot()
            elif self.prepare_time > 15:
                self.finish_episode('RESET MOTION TIMEOUT')
            return
        self.elapsed += DT
        self.phase_time += DT
        if self.phase == 'POSITION TOOL':
            if self.move_toward([*self.behind, 0.20], 0.3) and self.phase_time > 0.7:
                self.phase, self.phase_time = 'LOWER TOOL', 0.0
        elif self.phase == 'LOWER TOOL':
            self.command[2] = max(0.020, self.command[2] - 0.12 * DT)
            if self.command[2] <= 0.020 and self.phase_time > 1.7:
                self.phase, self.phase_time = 'PUSH', 0.0
        elif self.phase == 'PUSH':
            speed = min(self.push_speed, self.phase_time * 2.0)
            travel = min(speed * DT, max(0, (TOOL_STOP_Y - self.command[1]) / self.direction[1]))
            self.command[:2] += self.direction * travel
            if self.command[1] >= TOOL_STOP_Y - 1e-8:
                self.phase, self.phase_time = 'RETRACT', 0.0
        else:
            self.command[2] = min(0.22, self.command[2] + 0.8 * DT)
            if self.phase_time < 0.5:
                self.command[:2] -= self.direction * 0.12 * DT
        self.drive()
        p.stepSimulation()
        self.record_collisions()
        pos = np.array(p.getBasePositionAndOrientation(self.puck)[0])
        velocity = np.array(p.getBaseVelocity(self.puck)[0])
        tip = p.getBasePositionAndOrientation(self.tool)[0]
        contacts = [c for c in p.getContactPoints(self.tool, self.puck) if c[9] > 1e-5]
        if tip[1] + TOOL_RADIUS > RELEASE_LINE_Y + 0.002:
            self.violation = True
        for body in self.pucks + self.opponents:
            if any(c[9] > 1e-5 for c in p.getContactPoints(self.arm, body)):
                self.violation = True
            if body != self.puck and any(c[9] > 1e-5 for c in p.getContactPoints(self.tool, body)):
                self.violation = True
        if contacts:
            if self.released or pos[1] >= RELEASE_LINE_Y:
                self.violation = True
            self.contact_seen = True
            self.separation_ticks = 0
            self.last_contact_position = pos.copy()
            self.last_contact_velocity = velocity.copy()
        elif self.contact_seen and not self.released and self.phase not in ('PUSH', 'LOWER TOOL', 'POSITION TOOL'):
            self.separation_ticks += 1
            if self.separation_ticks >= 6:
                self.released = True
                self.release_position = self.last_contact_position.copy()
                self.release_velocity = self.last_contact_velocity.copy()
                self.phase, self.phase_time = 'FREE SLIDE', 0.0
        if self.released:
            self.still_time = self.still_time + DT if self.all_settled() else 0.0
            if self.still_time >= 0.6:
                self.finish_shot('STOPPED')
                return
        if self.elapsed > 18:
            self.finish_shot('TIMEOUT')

    def finish_shot(self, reason):
        valid = reason == 'STOPPED' and self.released and not self.violation
        if not valid:
            self.invalid.add(self.puck)
        release_speed = 0 if self.release_velocity is None else np.linalg.norm(self.release_velocity[:2])
        self.shots.append(dict(shot=self.shot_number, valid=valid, reason=reason,
                               release_speed=float(release_speed)))
        print(f'  Finished: {reason}, valid={valid}, release speed={release_speed:.3f} m/s', flush=True)
        if self.shot_number == 3 or reason == 'TIMEOUT':
            self.finish_episode('SHOT TIMEOUT' if reason == 'TIMEOUT' else 'COMPLETE')
        else:
            self.shot_number += 1
            self.preparing, self.prepare_time = True, 0.0

    def finish_episode(self, reason):
        self.done = True
        scores, errors = [], []
        for body in self.pucks:
            pos = np.array(p.getBasePositionAndOrientation(body)[0])
            error = float(np.linalg.norm(pos[:2] - TARGET))
            on_table = 0.02 <= pos[0] <= 0.98 and -0.5 <= pos[1] <= 1.6 and pos[2] > 0
            scores.append(math.exp(-(error / 0.15) ** 2) if on_table and body not in self.invalid else 0.0)
            errors.append(error)
        blue_distances = [error for body, error in zip(self.pucks, errors)
                          if body not in self.invalid and
                          p.getBasePositionAndOrientation(body)[0][2] > 0]
        grey_distances = [float(np.linalg.norm(
            np.array(p.getBasePositionAndOrientation(body)[0][:2]) - TARGET))
            for body in self.opponents
            if p.getBasePositionAndOrientation(body)[0][2] > 0]
        blue_points = sum(d < min(grey_distances, default=float('inf'))
                          for d in blue_distances)
        grey_points = sum(d < min(blue_distances, default=float('inf'))
                          for d in grey_distances)
        self.reward = float(blue_points - grey_points) if reason == 'COMPLETE' else -3.0
        self.result = dict(episode=self.trial, reason=reason, reward=self.reward,
            blue_points=blue_points, grey_points=grey_points,
            blue_errors_m=errors, grey_errors_m=grey_distances,
            shots=self.shots.copy(), collision_pairs=len(self.collision_pairs),
            friction=self._surface_friction, restitution=self._pair_restitution)
        print(f'\n--- EPISODE {self.trial}: {reason} ---')
        print(f'Blue points: {blue_points} | Grey points: {grey_points}')
        print(f'FINAL REWARD: {self.reward:+.0f} (blue minus grey; range -3 to +3)')
        print(f'Colliding body pairs: {len(self.collision_pairs)}\n', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy', choices=['preset', 'random'], default='preset')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    env = ThreeVsThreeEnv(gui=not args.headless, seed=args.seed, policy=args.policy)
    paused, finished_at = False, None
    try:
        while p.isConnected(env.client):
            tick = time.perf_counter()
            keys = p.getKeyboardEvents() if not args.headless else {}
            if keys.get(27, 0) & p.KEY_WAS_TRIGGERED:
                break
            if keys.get(32, 0) & p.KEY_WAS_TRIGGERED:
                paused = not paused
            if keys.get(ord('r'), 0) & p.KEY_WAS_TRIGGERED:
                env.reset()
                paused, finished_at = False, None
            if not paused:
                for _ in range(4):
                    env.step()
            if env.done:
                if args.headless:
                    if env.trial >= args.episodes:
                        break
                    env.reset()
                elif not args.once:
                    if finished_at is None:
                        finished_at = time.perf_counter()
                    if not paused and time.perf_counter() - finished_at > 6:
                        env.reset()
                        finished_at = None
            if not args.headless:
                time.sleep(max(0, 1 / 60 - (time.perf_counter() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == '__main__':
    main()
