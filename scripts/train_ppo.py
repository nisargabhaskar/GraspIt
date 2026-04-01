#!/usr/bin/env python3
"""Train PPO with VecNormalize, curriculum sync, and TensorBoard logging."""

from __future__ import annotations

import argparse
import copy
import os

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

import grasp_env  # noqa: F401 — register GraspItPyBullet-v0
from grasp_env.logging_callback import GraspTrainingCallback


def make_env(rank: int, seed: int):
    def _init():
        env = gym.make("GraspItPyBullet-v0")
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(n_envs: int, seed: int, subprocess: bool):
    if subprocess and n_envs > 1:
        return SubprocVecEnv([make_env(i, seed) for i in range(n_envs)])
    return DummyVecEnv([make_env(i, seed) for i in range(n_envs)])


class SyncVecNormalizeEvalCallback(EvalCallback):
    """Copy obs/reward RMS from training VecNormalize before each eval."""

    def __init__(self, train_venv: VecNormalize, *args, **kwargs):
        self._train_venv = train_venv
        super().__init__(*args, **kwargs)

    def _on_step(self) -> bool:
        if (
            self.eval_freq > 0
            and self.n_calls > 0
            and (self.n_calls % self.eval_freq == 0)
        ):
            self.eval_env.obs_rms = copy.deepcopy(self._train_venv.obs_rms)
            if hasattr(self._train_venv, "ret_rms") and hasattr(self.eval_env, "ret_rms"):
                self.eval_env.ret_rms = copy.deepcopy(self._train_venv.ret_rms)
        return super()._on_step()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/grasp_ppo")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--subproc", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    tb = os.path.join(args.log_dir, "tb")

    train_venv = build_vec_env(args.n_envs, args.seed, args.subproc)
    train_venv = VecNormalize(
        train_venv,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        gamma=0.99,
    )

    eval_base = DummyVecEnv([make_env(0, args.seed + 10_000)])
    eval_venv = VecNormalize(
        eval_base,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
        training=False,
    )

    model = PPO(
        "MlpPolicy",
        train_venv,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=tb,
        device=args.device,
        seed=args.seed,
    )

    save_freq = max(10_000 // max(args.n_envs, 1), 1)
    checkpoint_cb = CheckpointCallback(
        save_freq=save_freq,
        save_path=args.log_dir,
        name_prefix="ppo_grasp",
        save_vecnormalize=True,
    )

    eval_freq = max(20_000 // max(args.n_envs, 1), save_freq)
    eval_cb = SyncVecNormalizeEvalCallback(
        train_venv,
        eval_venv,
        best_model_save_path=args.log_dir,
        log_path=args.log_dir,
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
    )

    grasp_cb = GraspTrainingCallback()

    model.learn(
        total_timesteps=args.timesteps,
        callback=[checkpoint_cb, eval_cb, grasp_cb],
        progress_bar=True,
    )
    model.save(os.path.join(args.log_dir, "ppo_grasp_final"))
    train_venv.save(os.path.join(args.log_dir, "vecnormalize.pkl"))


if __name__ == "__main__":
    main()
