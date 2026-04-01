"""Franka Panda: IK from Cartesian targets, gripper commands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data


@dataclass
class PandaIds:
    robot_id: int
    ee_link_index: int
    finger_joints: tuple[int, int]
    arm_joints: tuple[int, ...]


def _find_ee_link(robot_id: int, client: int) -> int:
    n = p.getNumJoints(robot_id, physicsClientId=client)
    for i in range(n):
        info = p.getJointInfo(robot_id, i, physicsClientId=client)
        name = info[12].decode("utf-8")
        if "panda_hand" in name or name.endswith("hand"):
            return i
    return n - 1


def load_panda(client: int, base_pos: list[float], base_orn: list[float]) -> PandaIds:
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    uid = p.loadURDF(
        "franka_panda/panda.urdf",
        basePosition=base_pos,
        baseOrientation=base_orn,
        useFixedBase=True,
        physicsClientId=client,
    )
    n = p.getNumJoints(uid, physicsClientId=client)
    arm: list[int] = []
    fingers: list[int] = []
    for i in range(n):
        info = p.getJointInfo(uid, i, physicsClientId=client)
        name = info[12].decode("utf-8")
        if "finger_joint" in name:
            fingers.append(i)
        elif name.startswith("panda_joint"):
            arm.append(i)
    arm = sorted(arm)[:7]
    fingers = sorted(fingers)[:2]
    ee = _find_ee_link(uid, client)
    ids = PandaIds(
        robot_id=uid,
        ee_link_index=ee,
        finger_joints=(fingers[0], fingers[1]),
        arm_joints=tuple(arm),
    )

    for j in ids.arm_joints:
        p.resetJointState(uid, j, 0.0, physicsClientId=client)
    for j in ids.finger_joints:
        p.resetJointState(uid, j, 0.0, 0.0, physicsClientId=client)

    return ids


def get_ee_pose(
    ids: PandaIds, client: int
) -> tuple[np.ndarray, np.ndarray]:
    st = p.getLinkState(
        ids.robot_id,
        ids.ee_link_index,
        computeForwardKinematics=1,
        physicsClientId=client,
    )
    pos = np.array(st[4], dtype=np.float64)
    orn = np.array(st[5], dtype=np.float64)
    return pos, orn


def compute_ik(
    ids: PandaIds,
    client: int,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    rest_poses: list[float] | None,
) -> np.ndarray:
    lowers = []
    uppers = []
    ranges = []
    for j in ids.arm_joints:
        info = p.getJointInfo(ids.robot_id, j, physicsClientId=client)
        lows, highs = float(info[8]), float(info[9])
        lowers.append(lows)
        uppers.append(highs)
        ranges.append(highs - lows)

    if rest_poses is None:
        rest_poses = [0.0] * 7

    sol = np.array(
        p.calculateInverseKinematics(
            ids.robot_id,
            ids.ee_link_index,
            targetPosition=target_pos.tolist(),
            targetOrientation=target_quat.tolist(),
            lowerLimits=lowers,
            upperLimits=uppers,
            jointRanges=ranges,
            restPoses=rest_poses,
            maxNumIterations=80,
            residualThreshold=1e-4,
            physicsClientId=client,
        ),
        dtype=np.float64,
    )
    n = len(ids.arm_joints)
    q = sol[:n] if sol.shape[0] >= n else np.array(rest_poses[:n], dtype=np.float64)
    if not np.all(np.isfinite(q)):
        return np.array(rest_poses[: len(ids.arm_joints)], dtype=np.float64)
    return q


def set_arm_positions(
    ids: PandaIds,
    client: int,
    target_q: np.ndarray,
    max_force: float = 120.0,
) -> None:
    for idx, j in enumerate(ids.arm_joints):
        p.setJointMotorControl2(
            ids.robot_id,
            j,
            p.POSITION_CONTROL,
            targetPosition=float(target_q[idx]),
            force=max_force,
            physicsClientId=client,
        )


def set_gripper_finger_positions(
    ids: PandaIds,
    client: int,
    finger_pos: float,
    max_force: float = 40.0,
) -> None:
    """Finger joint target in [0, 0.04]: 0 open, 0.04 closed (Franka hand convention)."""
    fp = float(np.clip(finger_pos, 0.0, 0.04))
    for j in ids.finger_joints:
        p.setJointMotorControl2(
            ids.robot_id,
            j,
            p.POSITION_CONTROL,
            targetPosition=fp,
            force=max_force,
            physicsClientId=client,
        )


def get_finger_closure(ids: PandaIds, client: int) -> float:
    """Sum of finger joint positions (~0 open, ~0.08 when closed)."""
    s0 = p.getJointState(ids.robot_id, ids.finger_joints[0], physicsClientId=client)[0]
    s1 = p.getJointState(ids.robot_id, ids.finger_joints[1], physicsClientId=client)[0]
    return float(max(0.0, s0 + s1))


def get_arm_state(ids: PandaIds, client: int) -> tuple[np.ndarray, np.ndarray]:
    pos = []
    vel = []
    for j in ids.arm_joints:
        st = p.getJointState(ids.robot_id, j, physicsClientId=client)
        pos.append(st[0])
        vel.append(st[1])
    return np.array(pos, dtype=np.float64), np.array(vel, dtype=np.float64)
