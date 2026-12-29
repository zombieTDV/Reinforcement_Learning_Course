"""Các thành phần dùng chung cho Lab 2: tạo môi trường, siêu tham số, kết quả huấn luyện.

File này KHÔNG chứa thuật toán. Nó chỉ định nghĩa:
    - make_env():       tạo môi trường FrozenLake / CliffWalking.
    - TrainConfig:      gom toàn bộ siêu tham số (α, γ, ε, số episode, ...) vào một chỗ.
    - TrainingResult:   gom mọi thứ thu được sau khi huấn luyện (Q-table, reward mỗi episode, ...).

Q-learning (q_learning.py) và SARSA (sarsa.py) đều dùng chung 3 thứ này,
nhờ vậy hai thuật toán được so sánh trong cùng điều kiện.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

# Tên 4 hành động của FrozenLake, đúng thứ tự Gymnasium định nghĩa:
# 0 = LEFT, 1 = DOWN, 2 = RIGHT, 3 = UP.
FROZENLAKE_ACTION_NAMES = ("LEFT", "DOWN", "RIGHT", "UP")

# CliffWalking dùng thứ tự khác: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT.
CLIFFWALKING_ACTION_NAMES = ("UP", "RIGHT", "DOWN", "LEFT")


def make_frozenlake(map_name: str = "4x4", is_slippery: bool = True) -> gym.Env:
    """Tạo môi trường FrozenLake.

    map_name:     "4x4" (16 trạng thái) hoặc "8x8" (64 trạng thái).
    is_slippery:  True  -> môi trường ngẫu nhiên: agent chỉ đi đúng hướng với xác suất 1/3,
                           2/3 còn lại bị trượt sang hai hướng vuông góc.
                  False -> môi trường tất định: chọn hướng nào đi đúng hướng đó.

    Giới hạn bước của một episode: 100 bước cho 4x4 và 200 bước cho 8x8
    (bản đồ 8x8 dài hơn nên cần nhiều bước hơn để kịp đến đích khi bị trượt).
    """
    max_steps = 100 if map_name == "4x4" else 200
    return gym.make(
        "FrozenLake-v1",
        map_name=map_name,
        is_slippery=is_slippery,
        max_episode_steps=max_steps,
    )


def make_cliffwalking() -> gym.Env:
    """Tạo môi trường CliffWalking (lưới 4x12) để minh họa tính "an toàn" của SARSA.

    Mỗi bước bị -1. Rơi xuống vực bị -100 và bị đưa về ô START (episode KHÔNG kết thúc).
    Gymnasium không giới hạn số bước cho môi trường này, nên ta đặt 500 bước
    để tránh episode chạy mãi khi Q-table còn tệ.
    """
    return gym.make("CliffWalking-v0", max_episode_steps=500)


def is_fall(reward: float, terminated: bool) -> bool:
    """Bước vừa rồi có phải là "rơi xuống chỗ nguy hiểm" không?

    - FrozenLake:   episode kết thúc (terminated) mà reward = 0, nghĩa là rơi xuống hố
                    (tới GOAL thì reward = 1).
    - CliffWalking: reward = -100, nghĩa là rơi xuống vực.
    """
    fell_in_hole = terminated and reward == 0
    fell_off_cliff = reward <= -100
    return fell_in_hole or fell_off_cliff


@dataclass
class TrainConfig:
    """Toàn bộ siêu tham số của một lần huấn luyện.

    Ý nghĩa từng tham số:
        episodes:        số episode huấn luyện.
        alpha (α):       learning rate, tức là mỗi lần cập nhật kéo Q(s,a) về phía target bao nhiêu.
        gamma (γ):       discount factor, tức là coi trọng phần thưởng tương lai bao nhiêu.
        epsilon_start:   ε ban đầu. Đề yêu cầu ε = 1.0 (lúc đầu hoàn toàn khám phá).
        epsilon_min:     ε không bao giờ giảm thấp hơn giá trị này.
        epsilon_decay:   sau MỖI episode: ε ← max(epsilon_min, ε × epsilon_decay).
                         Gán 1.0 nếu muốn giữ ε cố định.
        eval_every:      cứ sau bao nhiêu episode thì dừng lại đánh giá chính sách greedy.
        eval_episodes:   số episode chạy trong mỗi lần đánh giá greedy.
        seed:            hạt giống ngẫu nhiên, đảm bảo chạy lại ra đúng kết quả cũ.
        alpha_decay:     sau MỖI episode: α ← max(alpha_min, α × alpha_decay).
                         Mặc định 1.0 = giữ α cố định. Giảm α giúp Q bớt dao động ở cuối quá trình train.
        alpha_min:       α không bao giờ giảm thấp hơn giá trị này.
    """

    episodes: int = 20_000
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.9995
    eval_every: int = 500
    eval_episodes: int = 200
    seed: int = 0
    alpha_decay: float = 1.0
    alpha_min: float = 0.0


@dataclass
class TrainingResult:
    """Kết quả sau khi huấn luyện, dùng để vẽ đồ thị và trả lời câu hỏi.

    Mọi mảng có độ dài = số episode huấn luyện (phần tử thứ i ứng với episode thứ i):
        episode_rewards:   tổng reward của episode (FrozenLake: 1 nếu tới GOAL, 0 nếu không).
        episode_lengths:   số bước của episode.
        episode_fell:      số lần agent rơi xuống hố/vực trong episode (xem is_fall()).
                           FrozenLake: 0 hoặc 1 (rơi hố thì episode kết thúc luôn).
                           CliffWalking: có thể > 1 (rơi vực bị đưa về START rồi đi tiếp).
        epsilons:          giá trị ε đã dùng trong episode đó.

    Đánh giá greedy định kỳ (cứ eval_every episode một lần):
        eval_at_episode:   các mốc episode đã đánh giá.
        eval_win_rate:     tỉ lệ thắng của chính sách greedy (argmax Q) tại mốc đó, KHÔNG khám phá.
        q_snapshots:       bản sao Q-table tại mốc đó, dùng để vẽ quá trình Q-table hội tụ.
    """

    algorithm: str
    config: TrainConfig
    q_table: np.ndarray
    episode_rewards: np.ndarray
    episode_lengths: np.ndarray
    episode_fell: np.ndarray
    epsilons: np.ndarray
    eval_at_episode: list[int] = field(default_factory=list)
    eval_win_rate: list[float] = field(default_factory=list)
    q_snapshots: list[np.ndarray] = field(default_factory=list)
