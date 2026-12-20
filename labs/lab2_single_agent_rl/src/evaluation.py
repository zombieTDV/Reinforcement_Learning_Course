"""Đánh giá chính sách đã học: chỉ chọn hành động theo argmax Q, không khám phá (ε = 0)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from labs.lab2_single_agent_rl.src.common import is_fall
from labs.lab2_single_agent_rl.src.exploration import greedy_action


def evaluate_greedy_policy(
    env: gym.Env, q_table: np.ndarray, episodes: int, seed: int
) -> dict[str, float]:
    """Chạy `episodes` episode bằng chính sách greedy rồi trả về các chỉ số.

    Trả về:
        win_rate:     tỉ lệ episode tới được GOAL
                      (episode kết thúc bằng terminated và bước cuối không phải rơi hố).
        mean_reward:  reward trung bình mỗi episode.
        mean_length:  số bước trung bình mỗi episode.

    Lưu ý: hàm dùng một `env` RIÊNG cho đánh giá. Nếu dùng chung env với lúc train,
    các lần reset khi đánh giá sẽ làm xáo trộn chuỗi ngẫu nhiên của quá trình train,
    và kết quả train sẽ không lặp lại được.
    """
    rng = np.random.default_rng(seed)
    wins = 0
    total_reward = 0.0
    total_length = 0

    state, _ = env.reset(seed=seed)
    for _ in range(episodes):
        episode_reward = 0.0
        while True:
            action = greedy_action(q_table, state, rng)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
            total_length += 1
            if terminated or truncated:
                # Thắng = episode kết thúc (terminated) mà KHÔNG phải do rơi hố.
                # Nếu chỉ bị truncated (hết số bước cho phép) thì không tính là thắng.
                if terminated and not is_fall(reward, terminated):
                    wins += 1
                break
        total_reward += episode_reward
        state, _ = env.reset()

    return {
        "win_rate": wins / episodes,
        "mean_reward": total_reward / episodes,
        "mean_length": total_length / episodes,
    }


def greedy_path(env: gym.Env, q_table: np.ndarray, max_steps: int = 100) -> list[int]:
    """Đi thử MỘT lần theo chính sách greedy và trả về danh sách các ô đã đi qua.

    Dùng cho môi trường KHÔNG trơn trượt để in ra "đường đi tối ưu" mà agent đã học.
    Với môi trường trơn trượt, đường đi mỗi lần sẽ khác nhau.
    """
    rng = np.random.default_rng(0)
    state, _ = env.reset(seed=0)
    path = [int(state)]
    for _ in range(max_steps):
        action = greedy_action(q_table, state, rng)
        state, _, terminated, truncated, _ = env.step(action)
        path.append(int(state))
        if terminated or truncated:
            break
    return path
