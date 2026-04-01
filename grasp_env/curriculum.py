"""Curriculum stages controlling object randomization difficulty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Primitive = Literal["box", "cylinder", "sphere"]


@dataclass(frozen=True)
class ObjectRandomizationConfig:
    allowed_primitives: tuple[Primitive, ...]
    scale_low: float
    scale_high: float
    mass_low: float
    mass_high: float
    lateral_noise: float
    yaw_noise: float
    lateral_friction_low: float
    lateral_friction_high: float


def config_for_stage(stage: int) -> ObjectRandomizationConfig:
    stage = max(0, min(stage, 3))
    if stage == 0:
        return ObjectRandomizationConfig(
            allowed_primitives=("box",),
            scale_low=0.04,
            scale_high=0.06,
            mass_low=0.1,
            mass_high=0.2,
            lateral_noise=0.02,
            yaw_noise=0.2,
            lateral_friction_low=0.6,
            lateral_friction_high=0.9,
        )
    if stage == 1:
        return ObjectRandomizationConfig(
            allowed_primitives=("box", "cylinder"),
            scale_low=0.035,
            scale_high=0.08,
            mass_low=0.08,
            mass_high=0.35,
            lateral_noise=0.035,
            yaw_noise=0.45,
            lateral_friction_low=0.45,
            lateral_friction_high=1.0,
        )
    if stage == 2:
        return ObjectRandomizationConfig(
            allowed_primitives=("box", "cylinder", "sphere"),
            scale_low=0.03,
            scale_high=0.1,
            mass_low=0.05,
            mass_high=0.55,
            lateral_noise=0.05,
            yaw_noise=0.65,
            lateral_friction_low=0.35,
            lateral_friction_high=1.15,
        )
    return ObjectRandomizationConfig(
        allowed_primitives=("box", "cylinder", "sphere"),
        scale_low=0.025,
        scale_high=0.12,
        mass_low=0.04,
        mass_high=0.75,
        lateral_noise=0.065,
        yaw_noise=0.85,
        lateral_friction_low=0.25,
        lateral_friction_high=1.35,
    )


def stage_for_timesteps(
    t: int,
    milestones: tuple[int, ...] = (50_000, 150_000, 350_000),
) -> int:
    """Piecewise-constant stage from global training timesteps."""
    s = 0
    for m in milestones:
        if t >= m:
            s += 1
    return min(s, 3)
