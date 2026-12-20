"""Tính đáp án chuẩn V*(s) bằng Value Iteration, CHỈ để kiểm tra Q-table đã hội tụ đúng chưa.

Q-learning và SARSA là thuật toán model-free: chúng KHÔNG dùng file này.
FrozenLake để lộ sẵn mô hình chuyển trạng thái env.unwrapped.P, nên ta dùng nó để
tính V* chính xác (như Lab 1), rồi so sánh với max_a Q(s, a) mà agent tự học được.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def optimal_state_values(env: gym.Env, gamma: float, tolerance: float = 1e-10) -> np.ndarray:
    """Value Iteration: lặp V(s) ← max_a Σ_{s'} p(s'|s,a) · [r + γ · V(s') · (1 − done)] tới khi hội tụ.

    env.unwrapped.P[s][a] là danh sách các bộ (xác suất, s', reward, done).
    """
    model = env.unwrapped.P
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    values = np.zeros(n_states)

    while True:
        new_values = np.zeros(n_states)
        for state in range(n_states):
            action_values = [
                sum(prob * (reward + gamma * values[next_state] * (not done))
                    for prob, next_state, reward, done in model[state][action])
                for action in range(n_actions)
            ]
            new_values[state] = max(action_values)
        if np.max(np.abs(new_values - values)) < tolerance:
            return new_values
        values = new_values


def value_error(q_table: np.ndarray, optimal_values: np.ndarray) -> float:
    """Sai số TRUNG BÌNH giữa giá trị agent học được và giá trị tối ưu: mean_s |max_a Q(s,a) − V*(s)|.

    Q-table hội tụ về đáp án đúng thì sai số này tiến về 0.
    Dùng trung bình thay vì max vì một vài ô hiếm khi được ghé thăm (nằm xa đường đi tốt)
    sẽ học chậm. Nếu dùng max thì chỉ một ô như vậy cũng đủ che mất xu hướng hội tụ chung.
    """
    return float(np.mean(np.abs(q_table.max(axis=1) - optimal_values)))
