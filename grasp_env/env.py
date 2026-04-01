"""Gymnasium environment: Cartesian EE deltas + gripper, internal IK."""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces

from grasp_env.config import EnvConfig, RewardWeights
from grasp_env.curriculum import config_for_stage
from grasp_env.objects import spawn_object
from grasp_env.reward import RewardCalculator
from grasp_env.robot import (
    PandaIds,
    compute_ik,
    get_arm_state,
    get_ee_pose,
    get_finger_closure,
    load_panda,
    set_arm_positions,
    set_gripper_finger_positions,
)


class GraspBulletEnv(gym.Env):
    metadata = {"render_modes": ["human", None], "render_fps": 60}

    def __init__(
        self,
        render_mode: str | None = None,
        env_config: EnvConfig | None = None,
        curriculum_stage: int = 0,
    ):
        super().__init__()
        self.cfg = env_config or EnvConfig()
        if render_mode is not None:
            self.cfg.render_mode = render_mode
        self._curriculum_stage = max(0, min(int(curriculum_stage), 3))
        self._rng = random.Random(0)

        mode = p.GUI if self.cfg.render_mode == "human" else p.DIRECT
        self._cid = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81, physicsClientId=self._cid)
        p.setTimeStep(self.cfg.train.control_timestep, physicsClientId=self._cid)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.cfg.train.control_timestep,
            numSubSteps=self.cfg.train.physics_substeps,
            physicsClientId=self._cid,
        )

        self._plane = p.loadURDF("plane.urdf", [0, 0, 0], physicsClientId=self._cid)
        tz = self.cfg.success.table_z
        half = [0.35, 0.35, 0.02]
        t_col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=half, physicsClientId=self._cid
        )
        t_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half,
            rgbaColor=[0.82, 0.82, 0.88, 1.0],
            physicsClientId=self._cid,
        )
        self._table = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=t_col,
            baseVisualShapeIndex=t_vis,
            basePosition=[0.52, 0.0, tz - half[2]],
            physicsClientId=self._cid,
        )

        self._robot_base = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ids: PandaIds = load_panda(
            self._cid,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        self._reward_calc = RewardCalculator(self.cfg.reward)
        self._object_id: int | None = None
        self._steps = 0
        self._sustain = 0
        self._prev_action = np.zeros(7, dtype=np.float64)
        self._ep_return = 0.0
        self._reward_keys = tuple(RewardWeights.__dataclass_fields__.keys())

        lo = np.array(
            [-self.cfg.action.max_delta_pos] * 3
            + [-self.cfg.action.max_delta_rpy] * 3
            + [-1.0],
            dtype=np.float64,
        )
        hi = np.array(
            [self.cfg.action.max_delta_pos] * 3
            + [self.cfg.action.max_delta_rpy] * 3
            + [1.0],
            dtype=np.float64,
        )
        self.action_space = spaces.Box(lo, hi, dtype=np.float64)

        obs_dim = 32
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64
        )

    def set_curriculum_stage(self, stage: int) -> None:
        self._curriculum_stage = max(0, min(int(stage), 3))

    def _clear_object(self) -> None:
        if self._object_id is not None:
            p.removeBody(self._object_id, physicsClientId=self._cid)
            self._object_id = None

    def _panda_ready_q(self) -> np.ndarray:
        return np.array(
            [0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741], dtype=np.float64
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        self._clear_object()
        self._steps = 0
        self._sustain = 0
        self._ep_return = 0.0
        self._prev_action[:] = 0.0

        ocfg = config_for_stage(self._curriculum_stage)
        self._object_id = spawn_object(
            self._cid,
            ocfg,
            self._rng,
            self._robot_base,
            self.cfg.success.table_z,
        )

        q0 = self._panda_ready_q()
        for idx, j in enumerate(self.ids.arm_joints):
            p.resetJointState(
                self.ids.robot_id,
                j,
                float(q0[idx]),
                0.0,
                physicsClientId=self._cid,
            )
        set_gripper_finger_positions(self.ids, self._cid, 0.0)
        for _ in range(40):
            p.stepSimulation(physicsClientId=self._cid)

        obs = self._get_obs()
        info = {
            "curriculum_stage": self._curriculum_stage,
            "reward_components": {k: 0.0 for k in self._reward_keys},
        }
        return obs, info

    def _get_obs(self) -> np.ndarray:
        q, dq = get_arm_state(self.ids, self._cid)
        ee_pos, ee_quat = get_ee_pose(self.ids, self._cid)
        roll, pitch, yaw = p.getEulerFromQuaternion(ee_quat.tolist())
        if self._object_id is None:
            obj_pos = np.zeros(3)
            obj_orn = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            obj_pos, obj_orn = p.getBasePositionAndOrientation(
                self._object_id, physicsClientId=self._cid
            )
            obj_pos = np.array(obj_pos, dtype=np.float64)
        ox, oy, oz = p.getEulerFromQuaternion(obj_orn)

        rel = obj_pos - ee_pos
        ncontacts = self._count_hand_contacts()

        obs = np.concatenate(
            [
                q,
                dq,
                ee_pos - self._robot_base,
                np.array([roll, pitch, yaw], dtype=np.float64),
                obj_pos - self._robot_base,
                np.array([ox, oy, oz], dtype=np.float64),
                rel,
                np.array(
                    [min(1.0, get_finger_closure(self.ids, self._cid) / 0.08)],
                    dtype=np.float64,
                ),
                np.array([min(ncontacts, 6) / 6.0], dtype=np.float64),
                np.array([self._curriculum_stage / 3.0], dtype=np.float64),
            ]
        ).astype(np.float64)
        return obs

    def _count_hand_contacts(self) -> int:
        if self._object_id is None:
            return 0
        pts = p.getContactPoints(
            self.ids.robot_id,
            self._object_id,
            physicsClientId=self._cid,
        )
        return len(pts)

    def _gripper_cmd_to_finger(self, cmd: float) -> float:
        c = float(np.clip(cmd, -1.0, 1.0))
        t = (c + 1.0) * 0.5
        return float(t * 0.04)

    def _lift_grasp_predicates(
        self,
    ) -> tuple[bool, bool, float, float, int]:
        assert self._object_id is not None
        tz = self.cfg.success.table_z
        obj_pos, _ = p.getBasePositionAndOrientation(
            self._object_id, physicsClientId=self._cid
        )
        obj_pos = np.array(obj_pos, dtype=np.float64)
        obj_vel, _ = p.getBaseVelocity(self._object_id, physicsClientId=self._cid)
        obj_vel = np.array(obj_vel, dtype=np.float64)

        ee_pos, _ = get_ee_pose(self.ids, self._cid)
        st = p.getLinkState(
            self.ids.robot_id,
            self.ids.ee_link_index,
            computeLinkVelocity=1,
            physicsClientId=self._cid,
        )
        ee_lv = np.array(st[6], dtype=np.float64)

        lift_ok = float(obj_pos[2]) > tz + self.cfg.success.lift_height_above_table
        xy_err = float(np.linalg.norm((obj_pos - ee_pos)[:2]))
        closure = get_finger_closure(self.ids, self._cid)
        grasp_ok = (
            closure >= self.cfg.success.min_finger_closure
            and xy_err < self.cfg.success.max_horizontal_err
        )
        rel_sp = float(np.linalg.norm(obj_vel - ee_lv))
        if rel_sp > self.cfg.success.max_rel_speed:
            grasp_ok = False

        dist = float(np.linalg.norm(ee_pos - obj_pos))
        n_contacts = self._count_hand_contacts()
        return lift_ok, grasp_ok, dist, closure, n_contacts

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64).reshape(7)
        dpos = np.clip(a[:3], -self.cfg.action.max_delta_pos, self.cfg.action.max_delta_pos)
        drpy = np.clip(a[3:6], -self.cfg.action.max_delta_rpy, self.cfg.action.max_delta_rpy)

        ee_pos, ee_quat = get_ee_pose(self.ids, self._cid)
        roll, pitch, yaw = p.getEulerFromQuaternion(ee_quat.tolist())
        tgt_pos = ee_pos + dpos
        tgt_rpy = np.array([roll, pitch, yaw], dtype=np.float64) + drpy
        tgt_quat = np.array(
            p.getQuaternionFromEuler(tgt_rpy.tolist()), dtype=np.float64
        )

        q_prev, _ = get_arm_state(self.ids, self._cid)
        tgt_q = compute_ik(
            self.ids,
            self._cid,
            tgt_pos,
            tgt_quat,
            rest_poses=q_prev.tolist(),
        )
        set_arm_positions(self.ids, self._cid, tgt_q)

        finger = self._gripper_cmd_to_finger(float(a[6]))
        set_gripper_finger_positions(self.ids, self._cid, finger)

        for _ in range(self.cfg.train.physics_substeps):
            p.stepSimulation(physicsClientId=self._cid)

        self._steps += 1

        lift_ok, grasp_ok, dist, finger_closure, n_contacts = self._lift_grasp_predicates()
        sustained_achieved = False
        if lift_ok and grasp_ok:
            self._sustain += 1
            if self._sustain >= self.cfg.success.sustain_steps:
                sustained_achieved = True
        else:
            self._sustain = 0

        obj_z = 0.0
        if self._object_id is not None:
            obj_pos, _ = p.getBasePositionAndOrientation(
                self._object_id, physicsClientId=self._cid
            )
            obj_z = float(obj_pos[2])

        height_rel = obj_z - self.cfg.success.table_z

        openness = float(max(0.0, 0.08 - finger_closure))
        rb = self._reward_calc.compute(
            dist_ee_obj=dist,
            num_contacts=n_contacts,
            object_height_rel=height_rel,
            gripper_opening=openness,
            action=a,
            prev_action=self._prev_action,
            sustained_success_just_achieved=sustained_achieved,
        )
        self._prev_action = a.copy()
        self._ep_return += rb.total

        terminated = sustained_achieved
        truncated = self._steps >= self.cfg.train.max_episode_steps

        obj_xy = np.array([0.0, 0.0])
        if self._object_id is not None:
            obj_pos, _ = p.getBasePositionAndOrientation(
                self._object_id, physicsClientId=self._cid
            )
            obj_xy = np.array(obj_pos[:2])
        if obj_z < self.cfg.success.table_z - 0.08 or np.linalg.norm(obj_xy) > 1.2:
            truncated = True

        obs = self._get_obs()
        info: dict[str, Any] = {
            "reward_components": rb.components,
            "reward_weighted": rb.weighted,
            "curriculum_stage": self._curriculum_stage,
            "sustain_count": self._sustain,
        }
        if terminated or truncated:
            success = bool(terminated)
            info["episode"] = {
                "r": float(self._ep_return),
                "l": float(self._steps),
                "success": float(success),
            }

        return obs, rb.total, terminated, truncated, info

    def close(self) -> None:
        if p.isConnected(physicsClientId=self._cid):
            p.disconnect(self._cid)

    def render(self) -> None:
        pass
