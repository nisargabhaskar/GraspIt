"""Dataclasses for reward weights, success checks, and env hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RewardWeights:
    """Weighted sum R = sum_i w_i * c_i. Tune weights here."""

    time_penalty: float = -0.001
    approach_dist: float = -0.15
    contact_bonus: float = 0.02
    lift_height: float = 8.0
    grasp_width: float = -0.05
    action_smoothness: float = -0.05
    success_bonus: float = 1.0


@dataclass
class SuccessConfig:
    """Sustained success: lift_ok and grasp_ok for sustain_steps consecutive steps."""

    sustain_steps: int = 25
    lift_height_above_table: float = 0.05
    max_horizontal_err: float = 0.12
    max_rel_speed: float = 0.25
    min_finger_closure: float = 0.055
    table_z: float = 0.625


@dataclass
class ActionConfig:
    """Cartesian deltas per step (clipped in env)."""

    max_delta_pos: float = 0.02
    max_delta_rpy: float = 0.15


@dataclass
class TrainConfig:
    max_episode_steps: int = 400
    control_timestep: float = 1.0 / 240.0
    physics_substeps: int = 4


@dataclass
class EnvConfig:
    reward: RewardWeights = field(default_factory=RewardWeights)
    success: SuccessConfig = field(default_factory=SuccessConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    render_mode: str | None = None
