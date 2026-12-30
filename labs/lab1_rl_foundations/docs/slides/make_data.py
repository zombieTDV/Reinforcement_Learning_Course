"""Chạy code trong src/ để lấy dữ liệu vẽ hình cho slide Lab 1, lưu vào data.json.

    python -m labs.lab1_rl_foundations.docs.slides.make_data

Cùng cấu hình và seed với báo cáo (configs/config_lab1_csr.yaml).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from labs.lab1_rl_foundations.src.agents import PolicyAgent, RandomAgent, play_episodes
from labs.lab1_rl_foundations.src.discretizer import StateDiscretizer
from labs.lab1_rl_foundations.src.dynamic_programming import PolicyIteration, ValueIteration
from labs.lab1_rl_foundations.src.empirical_model import EmpiricalModel, TransitionSampler

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE.parents[1] / "configs/config_lab1_csr.yaml").read_text(encoding="utf-8"))
SEED, GAMMA, EPS = CONFIG["seed"], CONFIG["phase3"]["gamma"], CONFIG["phase3"]["eps"]


def play_with_reason(env: gym.Env, agent, episodes: int) -> tuple[list, list]:
    """Như play_episodes, nhưng ghi thêm lý do dừng: "x" (ra biên), "theta" (đổ gậy), "time" (đủ 500 bước)."""
    returns, reasons = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=SEED + i)
        total, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            total += float(reward)
        x, _, theta, _ = env.unwrapped.state  # float64, đúng số mà môi trường dùng để xét
        fell = abs(theta) > env.unwrapped.theta_threshold_radians
        returns.append(total)
        reasons.append("time" if truncated else "theta" if fell else "x")
        assert truncated or fell or abs(x) > env.unwrapped.x_threshold
    return returns, reasons


def main() -> None:
    data: dict = {"random": {}, "bins": {}}
    for env_id in CONFIG["phase1"]["environments"]:
        with gym.make(env_id) as env:
            agent = RandomAgent(env.action_space, SEED)
            data["random"][env_id] = play_episodes(env, agent, CONFIG["phase1"]["episodes"], SEED).tolist()

    samples = TransitionSampler(CONFIG["phase2"]["bounds"]).sample(CONFIG["phase2"]["n_samples"], SEED)
    for bins in CONFIG["phase2"]["bins"]:
        grid = StateDiscretizer(bins, CONFIG["phase2"]["bounds"])
        model = EmpiricalModel(grid)
        mdp = model.fit(samples, GAMMA)
        start = time.perf_counter()
        vi = ValueIteration(mdp, EPS).solve()
        seconds = time.perf_counter() - start
        with gym.make("CartPole-v1") as env:
            returns, reasons = play_with_reason(env, PolicyAgent(grid, vi.policy), CONFIG["phase3"]["eval_episodes"])
        data["bins"][bins] = {
            "cells": grid.n_cells, "coverage": model.coverage, "vi_sweeps": vi.iterations, "vi_seconds": round(seconds, 2),
            "mean": float(np.mean(returns)), "std": float(np.std(returns)),
        }
        print(bins, data["bins"][bins], {r: reasons.count(r) for r in set(reasons)})
        if bins == 10:
            pi = PolicyIteration(mdp, CONFIG["phase3"]["eps_eval"], "iterative").solve()
            cells = np.array([[np.ravel_multi_index((5, 5, t, w), grid.shape) for t in range(10)] for w in range(10)])
            data["dp"] = {
                "returns": returns, "reasons": reasons,
                "vi_deltas": [float(f"{d:.3g}") for d in vi.deltas], "pi_deltas": [float(f"{d:.3g}") for d in pi.deltas],
                "pi_rounds": pi.iterations, "same_policy": float(np.mean(vi.policy == pi.policy)),
                "slice_V": vi.V[cells].round(2).tolist(), "slice_policy": vi.policy[cells].tolist(),
            }
    with gym.make("CartPole-v1") as env:
        returns, reasons = play_with_reason(env, RandomAgent(env.action_space, SEED), CONFIG["phase3"]["eval_episodes"])
        data["random_eval"] = {"returns": returns, "reasons": reasons}
    (HERE / "data.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
