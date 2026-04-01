"""Decomposed reward: components, weighted terms, and scalar total."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grasp_env.config import RewardWeights


@dataclass
class RewardBreakdown:
    components: dict[str, float]
    weighted: dict[str, float]
    total: float


class RewardCalculator:
    def __init__(self, weights: RewardWeights):
        self.w = weights

    def compute(
        self,
        *,
        dist_ee_obj: float,
        num_contacts: int,
        object_height_rel: float,
        gripper_opening: float,
        action: np.ndarray,
        prev_action: np.ndarray,
        sustained_success_just_achieved: bool,
    ) -> RewardBreakdown:
        c_time = 1.0
        c_approach = float(dist_ee_obj)
        c_contact = float(min(num_contacts, 6))
        c_lift = float(max(0.0, object_height_rel))
        c_width = float(gripper_opening)
        c_smooth = float(np.sum(np.square(action - prev_action)))
        c_success = 1.0 if sustained_success_just_achieved else 0.0

        components = {
            "time_penalty": c_time,
            "approach_dist": c_approach,
            "contact_bonus": c_contact,
            "lift_height": c_lift,
            "grasp_width": c_width,
            "action_smoothness": c_smooth,
            "success_bonus": c_success,
        }

        weighted = {
            "time_penalty": self.w.time_penalty * c_time,
            "approach_dist": self.w.approach_dist * c_approach,
            "contact_bonus": self.w.contact_bonus * c_contact,
            "lift_height": self.w.lift_height * c_lift,
            "grasp_width": self.w.grasp_width * c_width,
            "action_smoothness": self.w.action_smoothness * c_smooth,
            "success_bonus": self.w.success_bonus * c_success,
        }
        total = float(sum(weighted.values()))
        return RewardBreakdown(components=components, weighted=weighted, total=total)
