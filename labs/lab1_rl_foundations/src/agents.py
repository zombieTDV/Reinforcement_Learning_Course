"""Mục 3 và bước 5 (mục 4.5) - Agent và cách chấm điểm trên môi trường thật.

CÔNG THỨC
    (13)  Random:   a ~ Uniform(A)              không nhìn trạng thái
    (14)  DP:       a = π*(s),  s = encode(o)   tra bảng policy
    (15)  Điểm một ván:  G = Σ_t r_t            (CartPole: bằng số bước giữ được gậy)
    (16)  Điểm trung bình sau n ván:  mean = (1/n) Σ_i G_i
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np

from labs.lab1_rl_foundations.src.discretizer import StateDiscretizer


class Agent(ABC):
    @abstractmethod
    def act(self, obs: np.ndarray) -> int:
        """Chọn hành động từ quan sát."""


class RandomAgent(Agent):
    """Công thức (13)."""

    def __init__(self, action_space: gym.Space, seed: int) -> None:
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.action_space.sample())


class PolicyAgent(Agent):
    """Công thức (14)."""

    def __init__(self, discretizer: StateDiscretizer, policy: np.ndarray) -> None:
        self.discretizer = discretizer
        self.policy = policy

    def act(self, obs: np.ndarray) -> int:
        return int(self.policy[self.discretizer.encode(obs)])


def describe_environment(env: gym.Env) -> dict[str, str]:
    """Mục 2: các thông tin đề yêu cầu in ra."""
    core = env.unwrapped
    if env.spec.id == "CartPole-v1":
        reward = "+1 mỗi bước"
        terminated = f"|x| > {core.x_threshold} hoặc |θ| > {np.degrees(core.theta_threshold_radians):.0f}°"
    elif env.spec.id == "MountainCar-v0":
        reward = "-1 mỗi bước"
        terminated = f"x >= {core.goal_position} và v >= {core.goal_velocity}"
    else:
        raise ValueError(f"Chưa mô tả môi trường {env.spec.id}.")
    return {
        "observation": str(env.observation_space),
        "action": str(env.action_space),
        "reward": reward,
        "terminated": terminated,
        "truncated": f"đủ {env.spec.max_episode_steps} bước",
    }


def play_episodes(env: gym.Env, agent: Agent, episodes: int, seed: int) -> np.ndarray:
    """Chơi `episodes` ván, trả về G của từng ván theo (15). Ván i dùng seed + i."""
    returns = np.zeros(episodes)
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            returns[i] += float(reward)
            done = terminated or truncated
    return returns
