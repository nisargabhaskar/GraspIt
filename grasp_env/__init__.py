"""Gymnasium PyBullet grasping environment."""

from gymnasium.envs.registration import register

from grasp_env.config import (
    ActionConfig,
    EnvConfig,
    RewardWeights,
    SuccessConfig,
    TrainConfig,
)
from grasp_env.env import GraspBulletEnv

register(
    id="GraspItPyBullet-v0",
    entry_point="grasp_env.env:GraspBulletEnv",
    max_episode_steps=400,
)

__all__ = [
    "GraspBulletEnv",
    "EnvConfig",
    "RewardWeights",
    "SuccessConfig",
    "ActionConfig",
    "TrainConfig",
]
