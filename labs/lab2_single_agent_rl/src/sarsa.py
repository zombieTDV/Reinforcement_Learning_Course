"""Bài 2: SARSA, thuật toán On-policy TD Control.

Tên SARSA lấy từ bộ 5 giá trị dùng cho MỘT lần cập nhật: (S, A, R, S', A').

Công thức cập nhật:

    Q(s, a) ← Q(s, a) + α · [ r + γ · Q(s', a') − Q(s, a) ]
                              └──── TD target ────┘

trong đó a' là hành động agent SẼ THỰC SỰ LÀM ở s', được chọn bằng chính ε-greedy.

Điểm mấu chốt (vì sao gọi là ON-policy):
    - Hành động thực hiện: chọn bằng ε-greedy.
    - TD target: cũng dùng hành động a' chọn bằng ε-greedy.
    => Agent học giá trị của ĐÚNG chính sách nó đang dùng để hành động, gồm cả những lần
       khám phá ngẫu nhiên. Vì vậy SARSA "biết" rằng đi sát hố thì thỉnh thoảng sẽ lỡ
       bước ngẫu nhiên rơi xuống, và học ra đường đi an toàn hơn.

So sánh với q_learning.py: cấu trúc giống hệt, chỉ khác 3 chỗ, được đánh dấu [KHÁC 1], [KHÁC 2], [KHÁC 3].
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from labs.lab2_single_agent_rl.src.common import TrainConfig, TrainingResult, is_fall
from labs.lab2_single_agent_rl.src.evaluation import evaluate_greedy_policy
from labs.lab2_single_agent_rl.src.exploration import decay_epsilon, epsilon_greedy_action


def sarsa_update(
    q_table: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    next_action: int,
    terminated: bool,
    alpha: float,
    gamma: float,
) -> None:
    """Cập nhật MỘT ô Q(state, action) theo SARSA (sửa trực tiếp trong q_table).

    [KHÁC 1] So với Q-learning: hàm nhận thêm next_action (a') và dùng Q(s', a') thay cho max.
    """
    if terminated:
        td_target = reward
    else:
        td_target = reward + gamma * q_table[next_state, next_action]  # <-- dùng a' THỰC TẾ (on-policy)

    td_error = td_target - q_table[state, action]
    q_table[state, action] += alpha * td_error


def train_sarsa(
    env: gym.Env,
    config: TrainConfig,
    eval_env: gym.Env | None = None,
    on_episode: Callable[[int, TrainingResult], None] | None = None,
) -> TrainingResult:
    """Huấn luyện SARSA, đúng quy trình tóm tắt trong đề:

        Initialize Q
        For each episode:
            Reset environment
            Choose a (ε-greedy)
            Loop:
                Take action a
                Observe r, s'
                Choose a' (ε-greedy)
                Update Q(s, a)
                s ← s', a ← a'
            Until done
    """
    rng = np.random.default_rng(config.seed)

    # ---------- Bước 1–3: Khởi tạo môi trường, Q-table, siêu tham số ----------
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    epsilon = config.epsilon_start
    alpha = config.alpha

    episode_rewards = np.zeros(config.episodes)
    episode_lengths = np.zeros(config.episodes, dtype=int)
    episode_fell = np.zeros(config.episodes, dtype=int)
    epsilons = np.zeros(config.episodes)
    result = TrainingResult(
        "SARSA", config, q_table, episode_rewards, episode_lengths,
        episode_fell, epsilons,
    )

    env.reset(seed=config.seed)

    for episode in range(config.episodes):
        # ---------- Bước 4: Khởi tạo episode ----------
        state, _ = env.reset()                                          # Reset environment
        # [KHÁC 2] SARSA chọn hành động ĐẦU TIÊN ngay sau reset, TRƯỚC vòng lặp.
        action = epsilon_greedy_action(q_table, state, epsilon, rng)    # Choose a (ε-greedy)

        # ---------- Bước 5: Lặp đến khi kết thúc episode ----------
        while True:
            next_state, reward, terminated, truncated, _ = env.step(action)        # Take a, observe r, s'
            next_action = epsilon_greedy_action(q_table, next_state, epsilon, rng)  # Choose a' (ε-greedy)

            sarsa_update(                                                           # Update Q(s, a)
                q_table, state, action, reward, next_state, next_action, terminated,
                alpha, config.gamma,
            )

            episode_rewards[episode] += reward
            episode_lengths[episode] += 1
            episode_fell[episode] += is_fall(reward, terminated)

            # [KHÁC 3] a' vừa chọn ở trên CHÍNH LÀ hành động sẽ làm ở bước sau.
            # Không được chọn lại hành động mới ở đầu vòng lặp: nếu chọn lại thì giá trị
            # dùng để cập nhật và hành động thực tế sẽ khác nhau, và thuật toán không còn là SARSA.
            state, action = next_state, next_action                     # s ← s', a ← a'
            if terminated or truncated:                                 # Until done
                break

        # ---------- Bước 6: Kết thúc episode, giảm ε ----------
        epsilons[episode] = epsilon
        epsilon = decay_epsilon(epsilon, config.epsilon_decay, config.epsilon_min)
        alpha = max(config.alpha_min, alpha * config.alpha_decay)  # mặc định α giữ nguyên

        # ---------- Bước 7 (định kỳ): Đánh giá chính sách greedy ----------
        if eval_env is not None and (episode + 1) % config.eval_every == 0:
            metrics = evaluate_greedy_policy(
                eval_env, q_table, config.eval_episodes, seed=config.seed + 10_000
            )
            result.eval_at_episode.append(episode + 1)
            result.eval_win_rate.append(metrics["win_rate"])
            result.q_snapshots.append(q_table.copy())

        # Báo tiến độ cho bên ngoài (demo dùng để vẽ curve và để dừng giữa chừng).
        if on_episode is not None:
            on_episode(episode, result)

    return result
