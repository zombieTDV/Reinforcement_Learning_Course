"""Chính sách chọn hành động: greedy và ε-greedy, cùng cách giảm dần ε.

Đây là phần "chọn hành động" dùng chung cho cả Q-learning và SARSA.
"""

from __future__ import annotations

import numpy as np


def greedy_action(q_table: np.ndarray, state: int, rng: np.random.Generator) -> int:
    """Chọn hành động có Q(state, a) lớn nhất.

    Vì sao không dùng thẳng np.argmax?
        Lúc đầu Q-table toàn số 0, nên mọi hành động bằng nhau. np.argmax luôn trả về
        chỉ số NHỎ NHẤT (hành động 0 = LEFT). Khi đó agent "greedy" sẽ luôn đi LEFT,
        tức là một thiên lệch không có lý do.
        Vì vậy, khi có nhiều hành động cùng đạt giá trị lớn nhất, ta chọn NGẪU NHIÊN một trong số đó.
    """
    q_values = q_table[state]
    best_actions = np.flatnonzero(q_values == q_values.max())
    return int(rng.choice(best_actions))


def epsilon_greedy_action(
    q_table: np.ndarray, state: int, epsilon: float, rng: np.random.Generator
) -> int:
    """Chính sách ε-greedy.

    - Với xác suất ε:      chọn hành động NGẪU NHIÊN (khám phá, exploration).
    - Với xác suất 1 - ε:  chọn hành động TỐT NHẤT theo Q hiện tại (khai thác, exploitation).
    """
    n_actions = q_table.shape[1]
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return greedy_action(q_table, state, rng)


def decay_epsilon(epsilon: float, decay: float, epsilon_min: float) -> float:
    """Giảm ε sau mỗi episode theo cấp số nhân: ε ← max(ε_min, ε × decay).

    Ví dụ với ε bắt đầu = 1.0:
        decay = 0.99    -> sau ~460 episode ε chạm 0.01   (giảm RẤT nhanh)
        decay = 0.999   -> sau ~4 600 episode ε chạm 0.01
        decay = 0.9995  -> sau ~9 200 episode ε chạm 0.01
        decay = 0.9999  -> sau ~46 000 episode ε mới chạm 0.01 (giảm RẤT chậm)
    (Số episode ≈ ln(0.01) / ln(decay).)
    """
    return max(epsilon_min, epsilon * decay)
