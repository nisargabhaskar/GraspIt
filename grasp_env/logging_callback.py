"""SB3 callback: success rate, reward component means, episode length, curriculum."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from grasp_env.curriculum import stage_for_timesteps


class GraspTrainingCallback(BaseCallback):
    def __init__(
        self,
        curriculum_milestones: tuple[int, ...] = (50_000, 150_000, 350_000),
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._milestones = curriculum_milestones
        self._comp_sums: dict[str, float] = defaultdict(float)
        self._comp_counts = 0
        self._succ_window: list[float] = []
        self._ep_len_window: list[float] = []
        self._ep_ret_window: list[float] = []

    def _on_step(self) -> bool:
        infos: list[dict[str, Any]] = self.locals.get("infos", [])
        for info in infos:
            rc = info.get("reward_components")
            if isinstance(rc, dict):
                self._comp_counts += 1
                for k, v in rc.items():
                    self._comp_sums[k] += float(v)
            ep = info.get("episode")
            if isinstance(ep, dict):
                if "success" in ep:
                    self._succ_window.append(float(ep["success"]))
                if "l" in ep:
                    self._ep_len_window.append(float(ep["l"]))
                if "r" in ep:
                    self._ep_ret_window.append(float(ep["r"]))

        if self._succ_window:
            self.logger.record(
                "rollout/success_rate", float(np.mean(self._succ_window[-200:]))
            )
        if self._ep_len_window:
            self.logger.record(
                "rollout/ep_len_mean_recent",
                float(np.mean(self._ep_len_window[-200:])),
            )
        if self._ep_ret_window:
            self.logger.record(
                "rollout/ep_return_recent",
                float(np.mean(self._ep_ret_window[-200:])),
            )

        return True

    def _on_rollout_end(self) -> None:
        t = int(self.num_timesteps)
        stage = stage_for_timesteps(t, milestones=self._milestones)
        self.logger.record("curriculum/stage", float(stage))
        if self.training_env is not None:
            try:
                self.training_env.env_method("set_curriculum_stage", stage)
            except (AttributeError, TypeError):
                pass

        if self._comp_counts > 0:
            for k, s in self._comp_sums.items():
                self.logger.record(
                    f"reward_comp_mean/{k}", s / float(self._comp_counts)
                )
            self._comp_sums.clear()
            self._comp_counts = 0

        win = 500
        if len(self._succ_window) > win:
            self._succ_window = self._succ_window[-win:]
        if len(self._ep_len_window) > win:
            self._ep_len_window = self._ep_len_window[-win:]
        if len(self._ep_ret_window) > win:
            self._ep_ret_window = self._ep_ret_window[-win:]
