"""Spawn randomized rigid objects on the table."""

from __future__ import annotations

import random

import numpy as np
import pybullet as p

from grasp_env.curriculum import ObjectRandomizationConfig


def _sample_pose(
    rng: random.Random,
    cfg: ObjectRandomizationConfig,
    robot_base_xy: np.ndarray,
    table_z: float,
) -> tuple[list[float], list[float]]:
    dx = rng.uniform(-cfg.lateral_noise, cfg.lateral_noise)
    dy = rng.uniform(-cfg.lateral_noise, cfg.lateral_noise)
    x = float(robot_base_xy[0] + 0.45 + dx)
    y = float(robot_base_xy[1] + dy)
    z = table_z + 0.05
    yaw = rng.uniform(-cfg.yaw_noise, cfg.yaw_noise)
    quat = p.getQuaternionFromEuler([0.0, 0.0, yaw])
    return [x, y, z], [quat[0], quat[1], quat[2], quat[3]]


def spawn_object(
    client: int,
    cfg: ObjectRandomizationConfig,
    rng: random.Random,
    robot_base_xy: np.ndarray,
    table_z: float,
) -> int:
    primitive = rng.choice(cfg.allowed_primitives)
    scale = rng.uniform(cfg.scale_low, cfg.scale_high)
    mass = rng.uniform(cfg.mass_low, cfg.mass_high)
    mu = rng.uniform(cfg.lateral_friction_low, cfg.lateral_friction_high)

    pos, orn = _sample_pose(rng, cfg, robot_base_xy, table_z)
    half_extents = [scale, scale, scale]

    if primitive == "box":
        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=client,
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.2, 0.6, 0.9, 1.0],
            physicsClientId=client,
        )
    elif primitive == "cylinder":
        r = scale
        h = scale * 2.0
        col = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=r,
            height=h,
            physicsClientId=client,
        )
        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=r,
            length=h,
            rgbaColor=[0.9, 0.5, 0.2, 1.0],
            physicsClientId=client,
        )
    else:
        col = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=scale,
            physicsClientId=client,
        )
        vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=scale,
            rgbaColor=[0.5, 0.85, 0.4, 1.0],
            physicsClientId=client,
        )

    bid = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos,
        baseOrientation=orn,
        physicsClientId=client,
    )
    p.changeDynamics(
        bid,
        -1,
        lateralFriction=mu,
        spinningFriction=0.03,
        restitution=0.05,
        physicsClientId=client,
    )
    return bid
