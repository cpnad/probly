"""Robot Slide-and-Stop Demonstration -- no RL or Probly training yet.

Run: python slide_stop_demo.py
Dependencies: numpy, pybullet (includes the Panda robot assets).
Install: python -m pip install numpy pybullet
On Windows, a prebuilt alternative is:
    conda create -n slide-stop -c conda-forge python=3.12 numpy pybullet
    conda activate slide-stop

Keys: R = new random trial, SPACE = pause, ESC = exit.
The demonstration automatically starts a new trial after showing each result.
Use --once to keep the final result on screen.
Use --headless --trials 5 for a non-visual physics check.

Experiment:
  * Start, target, and release line are fixed.
  * Surface friction changes between trials and stays constant within a trial.
  * The controller receives no friction value and selects a random push speed.
  * A physical tool attached to the arm pushes the puck, then retracts.
  * The puck slides freely. No puck velocity, position, or force is injected.
  * Reward is computed ONLY after stopping: exp(-(error / 0.15)**2).

This is a mechanics demonstration, NOT a trained policy or an uncertainty model.
Future RL can replace choose_push_speed(); a history-based prediction model can
predict final stopping position, with Probly used to quantify its uncertainty.
Probe selection, multiple pushes, and uncertainty estimation are not implemented.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pybullet as p
import pybullet_data

# All distances are metres, time seconds, and speeds metres/second.
DT = 1 / 240
START = np.array([0.55, -0.24, 0.013])
TARGET = np.array([0.55, 0.45])
RELEASE_LINE_Y = 0.0
TOOL_STOP_Y = -0.075  # The physical tool stays behind the red line.
TOOL_LENGTH = 0.13
TOOL_RADIUS = 0.018
FRICTION_RANGE = (0.025, 0.12)
SPEED_RANGE = (0.35, 0.85)
HIT_RADIUS = 0.06


def choose_push_speed(rng):
    """Baseline action selection: no friction argument, no learned policy."""
    return float(rng.uniform(*SPEED_RANGE))


class SlideStopDemo:
    def __init__(self, gui=True, seed=None):
        self.gui = gui
        self.rng = np.random.default_rng(seed)
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not open the PyBullet window.")
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.trial = 0
        self.reset()

    def box(self, half, position, color, solid=False):
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half) if solid else -1
        return p.createMultiBody(0, collision, visual, position)

    def ik(self, point):
        grasp = [point[0], point[1], point[2] + TOOL_LENGTH]
        return p.calculateInverseKinematics(
            self.arm, 11, grasp, p.getQuaternionFromEuler([math.pi, 0, 0]), maxNumIterations=80, residualThreshold=1e-5
        )

    def drive(self):
        angles = self.ik(self.command)
        p.setJointMotorControlArray(
            self.arm,
            list(range(7)),
            p.POSITION_CONTROL,
            targetPositions=angles[:7],
            forces=[87] * 4 + [12] * 3,
            positionGains=[0.35] * 7,
            velocityGains=[1] * 7,
        )

    def reset(self):
        self.trial += 1
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        p.setPhysicsEngineParameter(numSolverIterations=100)
        self._surface_friction = float(self.rng.uniform(*FRICTION_RANGE))
        self.push_speed = choose_push_speed(self.rng)
        floor = self.box([3, 3, 0.02], [0, 0, -0.10], [0.15, 0.18, 0.23, 1], True)
        table = self.box([0.48, 1.05, 0.03], [0.50, 0.55, -0.03], [0.73, 0.79, 0.84, 1], True)
        # Bullet combines the two lateral-friction coefficients. One is 1.0,
        # so the puck coefficient controls this contact pair's friction.
        p.changeDynamics(table, -1, lateralFriction=1.0, restitution=0)
        self.box([0.47, 0.006, 0.001], [0.50, RELEASE_LINE_Y, 0.001], [1, 0.2, 0.15, 1])
        self.box([0.47, 0.002, 0.001], [0.50, START[1], 0.001], [0.45, 0.48, 0.52, 1])
        for radius, color in [
            (0.18, [0.18, 0.35, 0.75, 1]),
            (0.12, [0.95, 0.95, 0.95, 1]),
            (HIT_RADIUS, [0.9, 0.2, 0.2, 1]),
            (0.008, [1, 0.85, 0.2, 1]),
        ]:
            visual = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=0.001, rgbaColor=color)
            z = 0.001 + (0.18 - radius) * 0.012
            p.createMultiBody(0, -1, visual, [*TARGET, z])
        self.arm = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        for j, angle in enumerate([0, -0.5, 0, -2.3, 0, 1.8, 0.8]):
            p.resetJointState(self.arm, j, angle)
        for j in (9, 10):
            p.setJointMotorControl2(self.arm, j, p.POSITION_CONTROL, 0, force=30)
        self.command = np.array([START[0], START[1] - 0.070, 0.16])
        for j, angle in enumerate(self.ik(self.command)[:7]):
            p.resetJointState(self.arm, j, angle)
        collision = p.createCollisionShape(p.GEOM_SPHERE, radius=TOOL_RADIUS)
        visual = p.createVisualShapeArray(
            shapeTypes=[p.GEOM_SPHERE, p.GEOM_CYLINDER],
            radii=[TOOL_RADIUS, 0.007],
            lengths=[0, TOOL_LENGTH],
            visualFramePositions=[[0, 0, 0], [0, 0, -TOOL_LENGTH / 2]],
            rgbaColors=[[1, 0.55, 0.05, 1], [0.25, 0.28, 0.32, 1]],
        )
        self.tool = p.createMultiBody(0.03, collision, visual, self.command, p.getQuaternionFromEuler([math.pi, 0, 0]))
        p.createConstraint(self.arm, 11, self.tool, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, TOOL_LENGTH], [0, 0, 0])
        for j in range(-1, p.getNumJoints(self.arm)):
            p.setCollisionFilterPair(self.arm, self.tool, j, -1, 0)
        collision = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.045, height=0.025)
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=0.045, length=0.025, rgbaColor=[0.04, 0.68, 0.75, 1])
        self.puck = p.createMultiBody(0.15, collision, visual, START)
        p.changeDynamics(
            self.puck,
            -1,
            lateralFriction=self._surface_friction,
            restitution=0,
            linearDamping=0,
            angularDamping=0,
            rollingFriction=0,
            spinningFriction=0,
        )
        self.phase = "LOWER TOOL"
        self.elapsed = self.phase_time = self.still_time = 0.0
        self.contact_seen = False
        self.separation_ticks = 0
        self.released = False
        self.release_position = self.release_velocity = None
        self.last_contact_position = self.last_contact_velocity = None
        self.violation = False
        self.done = False
        self.reward = None
        self.result = None
        self.hud = [-1] * 5
        self.path_point = START.copy()
        self.path_ticks = 0
        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
            p.resetDebugVisualizerCamera(1.95, 42, -48, [0.42, 0.43, 0.12])
            p.addUserDebugText("RELEASE LINE", [0.08, 0.02, 0.015], [0.8, 0.1, 0.05], 1.2)
            p.addUserDebugText("TARGET", [0.72, TARGET[1], 0.015], [0.1, 0.15, 0.2], 1.2)
        print(
            f"Trial {self.trial}: random commanded push speed = {self.push_speed:.3f} m/s; friction hidden.", flush=True
        )

    def step(self):
        if self.done:
            return
        self.elapsed += DT
        self.phase_time += DT
        if self.phase == "LOWER TOOL":
            self.command[2] = max(0.020, self.command[2] - 0.12 * DT)
            if self.command[2] <= 0.020 and self.phase_time > 1.4:
                self.phase, self.phase_time = "PUSH", 0.0
        elif self.phase == "PUSH":
            speed = min(self.push_speed, self.phase_time * 2.0)
            self.command[1] = min(TOOL_STOP_Y, self.command[1] + speed * DT)
            if self.command[1] >= TOOL_STOP_Y:
                self.phase, self.phase_time = "RETRACT / RELEASE", 0.0
        else:
            # Retraction uses robot control only. The puck is never teleported.
            self.command[2] = min(0.20, self.command[2] + 0.8 * DT)
            if self.phase_time < 0.5:
                self.command[1] -= 0.12 * DT
        self.drive()
        p.stepSimulation()
        pos = np.array(p.getBasePositionAndOrientation(self.puck)[0])
        vel, angular = p.getBaseVelocity(self.puck)
        tip = p.getBasePositionAndOrientation(self.tool)[0]
        # Bullet may report proximity points with zero normal force; those are
        # not actual pushes. Confirm separation across several physics steps.
        contacts = [c for c in p.getContactPoints(self.tool, self.puck) if c[9] > 1e-5]
        arm_contacts = [c for c in p.getContactPoints(self.arm, self.puck) if c[9] > 1e-5]
        if tip[1] + TOOL_RADIUS > RELEASE_LINE_Y + 0.002 or arm_contacts:
            self.violation = True
        if contacts:
            if self.released or pos[1] >= RELEASE_LINE_Y:
                self.violation = True
            self.contact_seen = True
            self.separation_ticks = 0
            self.last_contact_position = pos.copy()
            self.last_contact_velocity = np.array(vel)
        elif self.contact_seen and not self.released and self.phase != "PUSH":
            self.separation_ticks += 1
            if self.separation_ticks >= 6:
                self.released = True
                self.release_position = self.last_contact_position.copy()
                self.release_velocity = self.last_contact_velocity.copy()
                # Once released, the controller never attempts another push.
                self.phase, self.phase_time = "FREE SLIDE", 0.0
        if self.released:
            stopped = np.linalg.norm(vel) < 0.008 and np.linalg.norm(angular) < 0.10
            self.still_time = self.still_time + DT if stopped else 0.0
            if self.still_time >= 0.6:
                self.finish(pos, "STOPPED")
        if pos[2] < -0.03:
            self.finish(pos, "LEFT TABLE")
        elif self.elapsed > 15 and not self.done:
            self.finish(pos, "TIMEOUT")
        if self.gui:
            self.path_ticks += 1
            if self.path_ticks % 12 == 0:
                p.addUserDebugLine([*self.path_point[:2], 0.005], [*pos[:2], 0.005], [0.02, 0.55, 0.6], 2)
                self.path_point = pos.copy()

    def finish(self, pos, reason):
        if self.done:
            return
        self.done = True
        error = float(np.linalg.norm(pos[:2] - TARGET))
        valid = reason == "STOPPED" and self.released and not self.violation
        self.reward = math.exp(-((error / 0.15) ** 2)) if valid else -1.0
        self.phase = ("HIT" if error <= HIT_RADIUS else "MISS") if valid else reason + " / INVALID"
        self.result = dict(
            trial=self.trial,
            status=self.phase,
            valid=valid,
            error_m=error,
            reward=self.reward,
            friction=self._surface_friction,
            commanded_speed=self.push_speed,
            elapsed_s=self.elapsed,
            release_speed=0.0 if not self.released else float(np.linalg.norm(self.release_velocity[:2])),
            free_slide_m=0.0 if not self.released else float(np.linalg.norm(pos[:2] - self.release_position[:2])),
            contact_seen=self.contact_seen,
            violation=self.violation,
        )
        print("Result: " + str(self.result), flush=True)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None, help="Optional reproducible random seed")
    parser.add_argument("--once", action="store_true", help="Keep final result instead of restarting")
    parser.add_argument("--headless", action="store_true", help="Run physics without a window")
    parser.add_argument("--trials", type=int, default=5, help="Number of headless trials")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    demo = SlideStopDemo(gui=not args.headless, seed=args.seed)
    paused, result_time = False, None
    try:
        while p.isConnected(demo.client):
            frame_start = time.perf_counter()
            keys = p.getKeyboardEvents() if not args.headless else {}
            if keys.get(27, 0) & p.KEY_WAS_TRIGGERED:
                break
            if keys.get(32, 0) & p.KEY_WAS_TRIGGERED:
                paused = not paused
            if keys.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED:
                demo.reset()
                paused, result_time = False, None
            if not paused:
                for _ in range(4):
                    demo.step()
            if demo.done:
                if args.headless:
                    if demo.trial >= args.trials:
                        break
                    demo.reset()
                elif not args.once:
                    if result_time is None:
                        result_time = time.perf_counter()
                    if not paused and time.perf_counter() - result_time > 5:
                        demo.reset()
                        result_time = None
            if not args.headless:
                time.sleep(max(0, 1 / 60 - (time.perf_counter() - frame_start)))
    finally:
        demo.close()


if __name__ == "__main__":
    main()
