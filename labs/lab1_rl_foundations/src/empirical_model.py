"""Bước 3 (mục 4.3) - Ước lượng P và R từ mẫu.

CÔNG THỨC
    Một mẫu là (s, a, r, s').  Đếm trên toàn bộ mẫu:

    (6)  P̂(s'|s,a) = N(s,a,s') / N(s,a)
    (7)  R̂(s,a)    = (tổng r của các mẫu (s,a)) / N(s,a)

    Quy ước khi N(s,a) = 0 (chưa có mẫu):  P̂(TERM|s,a) = 1,  R̂(s,a) = 0,
    tức là coi hành động chưa từng thử là xấu, để policy tránh nó.
"""

from __future__ import annotations

from typing import NamedTuple

import gymnasium as gym
import numpy as np
from scipy import sparse

from labs.lab1_rl_foundations.src.discretizer import StateDiscretizer
from labs.lab1_rl_foundations.src.mdp import MDP


class Transitions(NamedTuple):
    """N mẫu (s, a, r, s') còn ở dạng liên tục."""

    obs: np.ndarray  # (N, 4)
    action: np.ndarray  # (N,)
    reward: np.ndarray  # (N,)
    next_obs: np.ndarray  # (N, 4)
    terminated: np.ndarray  # (N,)


class TransitionSampler:
    """Lấy mẫu: đặt CartPole vào trạng thái ngẫu nhiên đều, chọn a ngẫu nhiên, step một bước."""

    def __init__(self, bounds: np.ndarray, env_id: str = "CartPole-v1") -> None:
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.env_id = env_id

    def sample(self, n_samples: int, seed: int) -> Transitions:
        rng = np.random.default_rng(seed)  # bộ sinh số ngẫu nhiên khóa seed để chạy lại ra y hệt
        # bounds có shape (4, 2): 4 hàng (x, v, θ, ω) x 2 cột [cột 0 = low, cột 1 = high]
        # uniform bốc đều n_samples điểm trong hộp 4D -> obs có shape (500000, 4)
        obs = rng.uniform(self.bounds[:, 0], self.bounds[:, 1], size=(n_samples, len(self.bounds)))
        action = rng.integers(0, 2, size=n_samples)  # bốc ngẫu nhiên 0 (trái) hoặc 1 (phải), shape (500000,)
        reward = np.empty(n_samples)  # cấp sẵn mảng trống để điền nhanh trong vòng for
        next_obs = np.empty_like(obs)  # shape (500000, 4)
        terminated = np.empty(n_samples, dtype=bool)  # True nếu bước đó làm đổ gậy / vượt biên

        with gym.make(self.env_id) as env:
            cartpole = env.unwrapped  # bóc vỏ TimeLimit để được gán thẳng cartpole.state = obs[k]
            cartpole.reset(seed=seed)
            for k in range(n_samples):
                cartpole.state = obs[k]
                cartpole.steps_beyond_terminated = None  # xóa cờ thua trước đó: mỗi mẫu là 1 bước độc lập
                next_obs[k], reward[k], terminated[k], _, _ = cartpole.step(int(action[k]))  # bỏ qua truncated, info
        return Transitions(obs.astype(np.float32), action, reward, next_obs, terminated)


class EmpiricalModel:
    """Đếm mẫu để có P̂, R̂ rồi đóng gói thành MDP."""

    def __init__(self, discretizer: StateDiscretizer, n_actions: int = 2) -> None:
        self.discretizer = discretizer  # vd 10 bins: n_cells=10000, terminal=10000, n_states=10001
        self.n_actions = n_actions
        # N(s,a): bảng (10000, 2) đếm số mẫu từng cặp (ô s, hành động a); vd N_sa[5595] = [24, 21]
        self.N_sa = np.zeros((discretizer.n_cells, n_actions), dtype=np.int64)

    def fit(self, data: Transitions, gamma: float) -> MDP:
        """Áp dụng (6) và (7) cho từng hành động."""
        # Nén 500k obs -> mã ô 0..9999; dòng nào terminated=True ép s_next thành 10000 (TERM)
        s = self.discretizer.encode(data.obs)  # (500000,) int64, vd s[:3] = [7486, 977, 1439]
        s_next = np.where(data.terminated, self.discretizer.terminal, self.discretizer.encode(data.next_obs))

        P, R = [], []
        for a in range(self.n_actions):  # tách riêng ~250k mẫu a=0 (trái) và ~250k mẫu a=1 (phải)
            chosen = data.action == a  # boolean mask lọc các dòng có hành động a
            P_a, R_a = self._estimate(a, s[chosen], data.reward[chosen], s_next[chosen])
            P.append(P_a)
            R.append(R_a)
        # P = (P_0, P_1) gồm 2 ma trận CSR (10001, 10001); R ghép 2 cột thành bảng (10001, 2)
        return MDP(P=tuple(P), R=np.column_stack(R), gamma=gamma)

    def _estimate(self, a: int, s: np.ndarray, r: np.ndarray, s_next: np.ndarray):
        size, terminal = self.discretizer.n_states, self.discretizer.terminal  # 10001, 10000

        # Đếm số lần nhảy (s -> s'): cặp tọa độ trùng nhau tự cộng dồn trong CSR
        # vd 10 bins, a=0: N_sas có 67,040 ô > 0; hàng 5595 = {5495:3, 5496:3, 5595:5, 5596:8, 10000:5}
        N_sas = sparse.csr_matrix((np.ones(len(s)), (s, s_next)), shape=(size, size))  # N(s,a,s')
        # Đếm tổng mẫu xuất phát từ mỗi ô s -> mẫu số N(s,a), shape (10001,); vd N_sa[5595]=24, N_sa[10000]=0
        N_sa = np.bincount(s, minlength=size)
        # Cộng tổng reward tại mỗi ô s -> tử số cho R̂(s,a); vd r_sum[5595]=24.0, r_sum[10000]=0.0
        r_sum = np.bincount(s, weights=r, minlength=size)
        self.N_sa[:, a] = N_sa[:terminal]  # lưu cột a (bỏ ô TERM=10000) để tính coverage

        seen = N_sa > 0  # 10 bins: 10,000 ô đầu True, riêng seen[10000] = False
        # Tính 1 / N_sa an toàn: chỗ N_sa == 0 điền 0.0 để tránh chia cho 0 (vd inverse[5595] = 1/24)
        inverse = np.divide(1.0, N_sa, out=np.zeros(size), where=seen)
        # Nhân đường chéo để chia từng hàng cho N_sa[s] -> xác suất P_a (hàng 5595 cộng lại = 1.0)
        P_a = sparse.diags(inverse) @ N_sas  # (6)
        # Thưởng trung bình từng ô -> R_a[0..9999] = 1.0, R_a[10000] = 0.0
        R_a = r_sum * inverse  # (7)

        # Hàng chưa có mẫu (ở 10 bins chỉ có empty=[10000]), và chính TERM: đi tới TERM với xác suất 1, reward 0.
        empty = np.flatnonzero(~seen)  # chỉ số các hàng chưa từng thấy mẫu
        to_terminal = sparse.csr_matrix(
            (np.ones(len(empty)), (empty, np.full(len(empty), terminal))), shape=(size, size)
        )
        # Cộng vào để đảm bảo mọi hàng (kể cả hàng 10000) đều có tổng xác suất = 1.0
        return (P_a + to_terminal).tocsr(), R_a

    @property
    def coverage(self) -> float:
        """Tỉ lệ cặp (s,a) có ít nhất một mẫu (vd 10 bins: 20,000/20,000 = 1.0)."""
        return float(np.mean(self.N_sa > 0))
