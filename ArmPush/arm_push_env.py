"""Franka Panda push task in PyBullet with sparse reward and discrete actions.

The arm moves its closed fingertips in the horizontal plane at a fixed height.
Each episode places a cube and a target region at random positions. The agent
gets reward 1 only when the cube centre enters the target region, otherwise 0.
No shaping reward is given, so the arm must discover pushing by exploration.

Interface (same as the SlideStop project):
    reset(seed) -> obs
    step(action) -> (obs, reward, terminated, truncated)
    attributes: name, obs_dim, n_actions, max_episode_steps, last_info, action_values
"""

from __future__ import annotations

import math

import numpy as np
import pybullet as p
import pybullet_data

# Distance between the cube start and the target centre, in metres.
DIFFICULTIES = {"easy": 0.10, "medium": 0.17, "hard": 0.24}

# 8 horizontal directions: E, NE, N, NW, W, SW, S, SE.
_ANGLES = np.arange(8) * (2 * math.pi / 8)
DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1).astype(np.float32)

EE_LINK = 11  # panda_grasptarget
ARM_JOINTS = list(range(7))
FINGER_JOINTS = [9, 10]
HOME = [0.0, -0.3, 0.0, -2.3, 0.0, 2.0, 0.785]

# Workspace limits (metres, robot base at the origin).
EE_X, EE_Y = (0.33, 0.72), (-0.27, 0.27)
TABLE_X, TABLE_Y = (0.28, 0.78), (-0.32, 0.32)
CUBE_X, CUBE_Y = (0.46, 0.62), (-0.12, 0.12)
TARGET_X, TARGET_Y = (0.38, 0.68), (-0.22, 0.22)
CENTER = np.array([0.53, 0.0], dtype=np.float32)
SCALE = 0.25


class ArmPushEnv:
    """Sparse-reward Panda push task.

    Args:
        difficulty: easy, medium or hard (cube-to-target distance), or a float in metres.
        max_episode_steps: Step limit per episode.
        step_size: Fingertip displacement per action, in metres.
        success_radius: Cube centre must be this close to the target centre.
        gui: Open the PyBullet viewer.
        substeps: Physics steps per action at 240 Hz.
    """

    n_actions = len(DIRECTIONS)
    obs_dim = 12

    def __init__(
        self,
        difficulty="medium",
        max_episode_steps=50,
        step_size=0.025,
        success_radius=0.04,
        gui=False,
        substeps=24,
    ):
        self.distance = float(DIFFICULTIES.get(difficulty, difficulty))
        self.name = f"armpush_{difficulty}"
        self.max_episode_steps = int(max_episode_steps)
        self.step_size = float(step_size)
        self.success_radius = float(success_radius)
        self.substeps = int(substeps)
        self.ee_z = 0.025
        self.action_values = DIRECTIONS.copy()
        self.last_info = {}
        self.gui = gui
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        self._build()

    # ------------------------------------------------------------------ setup
    def _build(self):
        c = self.cid
        p.resetSimulation(physicsClientId=c)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        p.setGravity(0, 0, -9.81, physicsClientId=c)
        p.setTimeStep(1 / 240, physicsClientId=c)
        self.plane = p.loadURDF("plane.urdf", physicsClientId=c)
        p.changeDynamics(self.plane, -1, lateralFriction=0.5, physicsClientId=c)
        self.robot = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=c)
        half = 0.025
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, rgbaColor=[0.2, 0.4, 0.9, 1], physicsClientId=c)
        self.cube = p.createMultiBody(0.2, col, vis, basePosition=[0.5, 0, half], physicsClientId=c)
        p.changeDynamics(self.cube, -1, lateralFriction=0.5, spinningFriction=0.001, physicsClientId=c)
        tvis = p.createVisualShape(
            p.GEOM_CYLINDER, radius=self.success_radius, length=0.002, rgbaColor=[0.1, 0.8, 0.2, 0.6], physicsClientId=c
        )
        self.target_marker = p.createMultiBody(0, -1, tvis, basePosition=[0.6, 0, 0.001], physicsClientId=c)
        self.down = p.getQuaternionFromEuler([math.pi, 0, 0])

    # ---------------------------------------------------------------- helpers
    def _ee_xy(self):
        return np.array(p.getLinkState(self.robot, EE_LINK, physicsClientId=self.cid)[4][:2], dtype=np.float32)

    def _cube_pose(self):
        pos, orn = p.getBasePositionAndOrientation(self.cube, physicsClientId=self.cid)
        yaw = p.getEulerFromQuaternion(orn)[2]
        return np.array(pos, dtype=np.float32), yaw

    def _ik(self, xy):
        return p.calculateInverseKinematics(
            self.robot,
            EE_LINK,
            [float(xy[0]), float(xy[1]), self.ee_z],
            self.down,
            maxNumIterations=60,
            residualThreshold=1e-4,
            physicsClientId=self.cid,
        )[:7]

    def _obs(self):
        ee = self._ee_xy()
        cube, yaw = self._cube_pose()
        cube = cube[:2]
        return np.concatenate(
            [
                (ee - CENTER) / SCALE,
                (cube - CENTER) / SCALE,
                [math.sin(yaw), math.cos(yaw)],
                (self.target - CENTER) / SCALE,
                (cube - ee) / SCALE,
                (self.target - cube) / SCALE,
            ]
        ).astype(np.float32)

    def _sample_layout(self, rng):
        cube = np.array([rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y)], dtype=np.float32)
        for _ in range(1000):
            angle = rng.uniform(0, 2 * math.pi)
            target = cube + self.distance * np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
            if TARGET_X[0] <= target[0] <= TARGET_X[1] and TARGET_Y[0] <= target[1] <= TARGET_Y[1]:
                break
        else:  # pragma: no cover - only for extreme custom distances
            raise RuntimeError("Could not place a reachable target; reduce the distance.")
        for _ in range(1000):
            ee = np.array([rng.uniform(0.36, 0.44), rng.uniform(-0.12, 0.12)], dtype=np.float32)
            if np.linalg.norm(ee - cube) > 0.08:
                break
        return cube, target.astype(np.float32), ee

    # -------------------------------------------------------------------- API
    def reset(self, seed=0):
        """Place cube, target and arm using a layout determined by ``seed``."""
        c = self.cid
        rng = np.random.default_rng(seed)
        cube, self.target, ee = self._sample_layout(rng)
        yaw = rng.uniform(-math.pi / 4, math.pi / 4)
        # Move the cube away, put the arm at its start pose, then place the cube.
        p.resetBasePositionAndOrientation(self.cube, [2, 2, 0.025], [0, 0, 0, 1], physicsClientId=c)
        for j, q in zip(ARM_JOINTS, HOME):
            p.resetJointState(self.robot, j, q, physicsClientId=c)
        for j in FINGER_JOINTS:
            p.resetJointState(self.robot, j, 0.0, physicsClientId=c)
        for _ in range(3):  # iterate IK from the current pose for accuracy
            q = self._ik(ee)
            for j, v in zip(ARM_JOINTS, q):
                p.resetJointState(self.robot, j, v, physicsClientId=c)
        self._hold(q)
        p.resetBasePositionAndOrientation(
            self.cube, [float(cube[0]), float(cube[1]), 0.025], p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=c
        )
        p.resetBaseVelocity(self.cube, [0, 0, 0], [0, 0, 0], physicsClientId=c)
        p.resetBasePositionAndOrientation(
            self.target_marker, [float(self.target[0]), float(self.target[1]), 0.001], [0, 0, 0, 1], physicsClientId=c
        )
        for _ in range(10):
            p.stepSimulation(physicsClientId=c)
        self.steps = 0
        self.last_info = dict(success=False, reason="", steps=0, seed=seed)
        return self._obs()

    def _hold(self, q):
        c = self.cid
        p.setJointMotorControlArray(
            self.robot, ARM_JOINTS, p.POSITION_CONTROL, targetPositions=q, forces=[200] * 7, physicsClientId=c
        )
        p.setJointMotorControlArray(
            self.robot, FINGER_JOINTS, p.POSITION_CONTROL, targetPositions=[0, 0], forces=[50, 50], physicsClientId=c
        )

    def step(self, action):
        """Move the fingertips one step in one of 8 directions."""
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError(f"Expected integer action in [0, {self.n_actions}).")
        c = self.cid
        goal = self._ee_xy() + self.step_size * DIRECTIONS[int(action)]
        goal = np.clip(goal, [EE_X[0], EE_Y[0]], [EE_X[1], EE_Y[1]])
        self._hold(self._ik(goal))
        for _ in range(self.substeps):
            p.stepSimulation(physicsClientId=c)
        self.steps += 1

        cube, _ = self._cube_pose()
        dist = float(np.linalg.norm(cube[:2] - self.target))
        off_table = not (TABLE_X[0] <= cube[0] <= TABLE_X[1] and TABLE_Y[0] <= cube[1] <= TABLE_Y[1]) or cube[2] < 0.0
        success = dist < self.success_radius
        terminated = success or off_table
        truncated = (not terminated) and self.steps >= self.max_episode_steps
        reward = 1.0 if success else 0.0
        reason = "SUCCESS" if success else "OFF_TABLE" if off_table else "TIMEOUT" if truncated else ""
        self.last_info = dict(success=success, reason=reason, steps=self.steps, cube_target_distance=dist)
        return self._obs(), reward, terminated, truncated

    def close(self):
        """Disconnect this physics client."""
        if self.cid is not None:
            p.disconnect(physicsClientId=self.cid)
            self.cid = None

    # ----------------------------------------------------- scripted reference
    def scripted_action(self):
        """A hand-written pusher used only to check that the task is solvable."""
        ee = self._ee_xy()
        cube, _ = self._cube_pose()
        cube = cube[:2]
        to_target = self.target - cube
        u = to_target / (np.linalg.norm(to_target) + 1e-8)
        behind = cube - 0.055 * u
        rel = ee - cube
        along = float(rel @ u)
        lateral = float(rel @ np.array([-u[1], u[0]]))
        if along < -0.035 and abs(lateral) < 0.015:
            desired = self.target - ee  # aligned behind the cube: push
        elif along > -0.035 and abs(lateral) < 0.04:
            # Too close on the wrong side: step sideways around the cube.
            side = np.array([-u[1], u[0]]) * (1 if lateral >= 0 else -1)
            desired = side * 0.06 - u * 0.03
        else:
            desired = behind - ee  # go to the pre-push point
        return int(np.argmax(DIRECTIONS @ desired))


def make_env(difficulty="medium", **kwargs):
    """Build an ArmPush environment."""
    return ArmPushEnv(difficulty, **kwargs)
