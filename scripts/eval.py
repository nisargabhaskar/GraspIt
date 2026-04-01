#!/usr/bin/env python3
"""Evaluate a saved PPO policy and VecNormalize statistics."""

from __future__ import annotations

import argparse
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import grasp_env  # noqa: F401


def make_env(seed: int):
    def _init():
        env = gym.make("GraspItPyBullet-v0")
        env.reset(seed=seed)
        return env

    return _init


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True, help="Path to .zip (e.g. best_model.zip)")
    ap.add_argument(
        "--vecnorm",
        type=str,
        default="",
        help="Path to vecnormalize.pkl (default: sibling of model in same dir)",
    )
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    vec_path = args.vecnorm
    if not vec_path:
        d = os.path.dirname(os.path.abspath(args.model))
        cand = os.path.join(d, "vecnormalize.pkl")
        vec_path = cand if os.path.isfile(cand) else ""

    venv = DummyVecEnv([make_env(args.seed)])
    if vec_path and os.path.isfile(vec_path):
        venv = VecNormalize.load(vec_path, venv)
        venv.training = False
        venv.norm_reward = False
    else:
        print("Warning: no VecNormalize stats found; running with raw observations.")

    model = PPO.load(args.model, env=venv, device=args.device)

    successes = []
    ep_lens = []
    returns = []

    obs = venv.reset()
    ep_ret = np.zeros(venv.num_envs)
    ep_len = np.zeros(venv.num_envs, dtype=np.int32)
    finished = 0
    total_steps = 0
    step_budget = args.episodes * 600

    while finished < args.episodes and total_steps < step_budget:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = venv.step(action)
        total_steps += 1
        ep_ret += rewards.flatten()
        ep_len += 1
        for i in range(venv.num_envs):
            if dones[i]:
                finished += 1
                returns.append(float(ep_ret[i]))
                ep_lens.append(int(ep_len[i]))
                info_i = infos[i]
                success = 0.0
                if isinstance(info_i, dict) and "episode" in info_i:
                    success = float(info_i["episode"].get("success", 0.0))
                successes.append(success)
                ep_ret[i] = 0.0
                ep_len[i] = 0
                if finished >= args.episodes:
                    break

    print(f"Episodes: {len(successes)}")
    print(f"Success rate: {np.mean(successes):.3f}")
    print(f"Mean return: {np.mean(returns):.3f} ± {np.std(returns):.3f}")
    print(f"Mean length: {np.mean(ep_lens):.1f} ± {np.std(ep_lens):.1f}")


if __name__ == "__main__":
    main()
