"""Bài 1: Q-learning, thuật toán Off-policy TD Control.

Công thức cập nhật:

    Q(s, a) ← Q(s, a) + α · [ r + γ · max_a' Q(s', a') − Q(s, a) ]
                              └──────── TD target ────────┘
                              └──────────────── TD error ───────────────┘

Điểm mấu chốt (vì sao gọi là OFF-policy):
    - Hành động agent THỰC SỰ làm được chọn bằng ε-greedy (behavior policy, có khám phá).
    - Nhưng TD target dùng max_a' Q(s', a'), tức là giá trị của hành động TỐT NHẤT ở s'
      (target policy = greedy), BẤT KỂ bước sau agent có thực sự làm hành động đó hay không.
    => Agent học về chính sách greedy trong khi hành động theo chính sách ε-greedy.
       Hai chính sách khác nhau, nên gọi là off-policy.

So sánh với sarsa.py: hai file có cấu trúc giống hệt nhau, chỉ khác ở PHẦN TD TARGET.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from labs.lab2_single_agent_rl.src.common import TrainConfig, TrainingResult, is_fall
from labs.lab2_single_agent_rl.src.evaluation import evaluate_greedy_policy
from labs.lab2_single_agent_rl.src.exploration import decay_epsilon, epsilon_greedy_action


def q_learning_update(
    q_table: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    terminated: bool,
    alpha: float,
    gamma: float,
) -> None:
    """Cập nhật MỘT ô Q(state, action) theo Q-learning (sửa trực tiếp trong q_table).

    terminated = True nghĩa là s' là trạng thái kết thúc (tới GOAL hoặc rơi hố).
    Ở trạng thái kết thúc không còn phần thưởng tương lai, nên target chỉ còn là r.

    Chú ý: nếu episode chỉ bị "truncated" (hết số bước cho phép) thì s' KHÔNG phải
    trạng thái kết thúc thật, nên vẫn phải cộng γ · max Q(s', ·).
    """
    if terminated:
        td_target = reward
    else:
        td_target = reward + gamma * np.max(q_table[next_state])  # <-- dùng MAX (off-policy)

    td_error = td_target - q_table[state, action]
    q_table[state, action] += alpha * td_error


def train_q_learning(
    env: gym.Env,
    config: TrainConfig,
    eval_env: gym.Env | None = None,
    on_episode: Callable[[int, TrainingResult], None] | None = None,
) -> TrainingResult:
    """Huấn luyện Q-learning trên môi trường rời rạc (FrozenLake, CliffWalking, ...).

    Các bước đúng theo đề bài:
        Bước 1. Khởi tạo: Q-table = 0, ε = 1.0.
        Bước 2. Lặp qua nhiều episode:
                    1. Reset môi trường
                    2. Chọn hành động theo ε-greedy
                    3. Nhận (s', r)
                    4. Cập nhật Q-table
                    5. Lặp đến khi kết thúc episode
                Sau mỗi episode thì giảm ε.

    eval_env: môi trường riêng để định kỳ đánh giá chính sách greedy. Nếu là None thì bỏ qua.
    """
    rng = np.random.default_rng(config.seed)

    # ---------- Bước 1: Khởi tạo ----------
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))
    epsilon = config.epsilon_start
    alpha = config.alpha

    # Các mảng ghi lại quá trình học (để vẽ đồ thị sau này).
    episode_rewards = np.zeros(config.episodes)
    episode_lengths = np.zeros(config.episodes, dtype=int)
    episode_fell = np.zeros(config.episodes, dtype=int)
    epsilons = np.zeros(config.episodes)
    result = TrainingResult(
        "Q-learning", config, q_table, episode_rewards, episode_lengths,
        episode_fell, epsilons,
    )

    # Seed môi trường MỘT lần duy nhất. Các lần reset() sau sẽ tiếp tục chuỗi ngẫu nhiên đó.
    env.reset(seed=config.seed)

    # ---------- Bước 2: Huấn luyện ----------
    for episode in range(config.episodes):
        state, _ = env.reset()                                          # 1. Reset môi trường

        while True:
            action = epsilon_greedy_action(q_table, state, epsilon, rng)  # 2. Chọn a theo ε-greedy
            next_state, reward, terminated, truncated, _ = env.step(action)  # 3. Nhận (s', r)

            q_learning_update(                                          # 4. Cập nhật Q-table
                q_table, state, action, reward, next_state, terminated,
                alpha, config.gamma,
            )

            # Ghi log của bước này.
            episode_rewards[episode] += reward
            episode_lengths[episode] += 1
            episode_fell[episode] += is_fall(reward, terminated)

            state = next_state
            if terminated or truncated:                                 # 5. Hết episode thì dừng
                break

        # Ghi lại ε đã dùng trong episode này, rồi giảm ε cho episode sau.
        epsilons[episode] = epsilon
        epsilon = decay_epsilon(epsilon, config.epsilon_decay, config.epsilon_min)
        alpha = max(config.alpha_min, alpha * config.alpha_decay)  # mặc định α giữ nguyên

        # Định kỳ đánh giá chính sách greedy để xem "tỉ lệ thắng tăng dần theo số episode".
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
