# GraspIt — PPO adaptive grasping (PyBullet)

Gymnasium environment for a Franka Panda in PyBullet with:

- **Actions:** Cartesian end-effector position/orientation deltas (+ gripper) in a 7D `Box`; inverse kinematics runs **inside** the env (policy never outputs joint targets).
- **Reward:** Weighted sum of named components (time penalty, approach distance, contacts, lift height, finger “openness”, action smoothness, success bonus). Weights live in [`grasp_env/config.py`](grasp_env/config.py) (`RewardWeights`).
- **Success:** Object lifted and grasped for **`SuccessConfig.sustain_steps`** consecutive physics steps (`grasp_env/config.py`).
- **Curriculum:** Object randomization ramps across stages 0→3; stage follows global timestep schedule in [`grasp_env/curriculum.py`](grasp_env/curriculum.py) and is pushed to all workers via `env_method("set_curriculum_stage", ...)` from [`grasp_env/logging_callback.py`](grasp_env/logging_callback.py).
- **Training:** Stable-Baselines3 **PPO** with **VecNormalize** (obs + reward), **TensorBoard** logs for success rate, recent episode length/return, mean reward components, and curriculum stage.

## Setup

Python **3.10–3.12** is recommended. **PyBullet** often installs from a wheel on those versions; on newer or unusual platforms it may compile from source (requires a working C++ toolchain).

```bash
cd /path/to/GraspIt
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Conda: `conda install -c conda-forge pybullet` then `pip install -e .` (without re-installing pybullet).

## Environment API

Register the env by importing the package, then `gym.make`:

```python
import grasp_env
import gymnasium as gym

env = gym.make("GraspItPyBullet-v0")
```

- **Action:** `shape (7,)`: `[dx, dy, dz, droll, dpitch, dyaw, gripper]`. Position deltas in meters, attitude in radians per step (clipped). Gripper in `[-1, 1]` maps to finger joints (`-1` open, `+1` closed).
- **Observation:** `shape (32,)`: arm `q`, `dq`, EE pose, object pose, relative vector, normalized finger closure, contact fraction, normalized curriculum stage.

## Training

```bash
python scripts/train_ppo.py --timesteps 500000 --n-envs 4 --log-dir runs/exp1
```

TensorBoard: `tensorboard --logdir runs/exp1/tb`

Checkpoints, `vecnormalize.pkl`, and `best_model.zip` are written under `--log-dir`.

## Evaluation

Load the policy **and** the same VecNormalize stats used during training:

```bash
python scripts/eval.py --model runs/exp1/best_model.zip --vecnorm runs/exp1/vecnormalize.pkl
```

If `--vecnorm` is omitted, `eval.py` looks for `vecnormalize.pkl` in the same directory as the model file.

## Tuning

- **Rewards:** Edit `RewardWeights` in [`grasp_env/config.py`](grasp_env/config.py).
- **Success / sustained grasp:** `SuccessConfig.sustain_steps`, `lift_height_above_table`, `min_finger_closure`, etc.
- **Curriculum pace:** `stage_for_timesteps` milestones in [`grasp_env/curriculum.py`](grasp_env/curriculum.py) and `GraspTrainingCallback` in `scripts/train_ppo.py`.
