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
        rng = np.random.default_rng(seed)
        obs = rng.uniform(self.bounds[:, 0], self.bounds[:, 1], size=(n_samples, len(self.bounds)))
        action = rng.integers(0, 2, size=n_samples)
        reward = np.empty(n_samples)
        next_obs = np.empty_like(obs)
        terminated = np.empty(n_samples, dtype=bool)

        with gym.make(self.env_id) as env:
            cartpole = env.unwrapped  # cần bản gốc để đặt trực tiếp trạng thái
            cartpole.reset(seed=seed)
            for k in range(n_samples):
                cartpole.state = obs[k]
                cartpole.steps_beyond_terminated = None  # mỗi mẫu là một bước độc lập
                next_obs[k], reward[k], terminated[k], _, _ = cartpole.step(int(action[k]))
        return Transitions(obs.astype(np.float32), action, reward, next_obs, terminated)


class EmpiricalModel:
    """Đếm mẫu để có P̂, R̂ rồi đóng gói thành MDP."""

    def __init__(self, discretizer: StateDiscretizer, n_actions: int = 2) -> None:
        self.discretizer = discretizer
        self.n_actions = n_actions
        self.N_sa = np.zeros((discretizer.n_cells, n_actions), dtype=np.int64)  # N(s,a)

    def fit(self, data: Transitions, gamma: float) -> MDP:
        """Áp dụng (6) và (7) cho từng hành động."""
        s = self.discretizer.encode(data.obs)
        s_next = np.where(data.terminated, self.discretizer.terminal, self.discretizer.encode(data.next_obs))

        P, R = [], []
        for a in range(self.n_actions):
            chosen = data.action == a
            P_a, R_a = self._estimate(a, s[chosen], data.reward[chosen], s_next[chosen])
            P.append(P_a)
            R.append(R_a)
        return MDP(P=tuple(P), R=np.column_stack(R), gamma=gamma)

    def _estimate(self, a: int, s: np.ndarray, r: np.ndarray, s_next: np.ndarray):
        size, terminal = self.discretizer.n_states, self.discretizer.terminal

        N_sas = sparse.csr_matrix((np.ones(len(s)), (s, s_next)), shape=(size, size))  # N(s,a,s')
        N_sa = np.bincount(s, minlength=size)  # N(s,a)
        r_sum = np.bincount(s, weights=r, minlength=size)
        self.N_sa[:, a] = N_sa[:terminal]

        seen = N_sa > 0
        inverse = np.divide(1.0, N_sa, out=np.zeros(size), where=seen)
        P_a = sparse.diags(inverse) @ N_sas  # (6)
        R_a = r_sum * inverse  # (7)

        # Hàng chưa có mẫu, và chính TERM: đi tới TERM với xác suất 1, reward 0.
        empty = np.flatnonzero(~seen)
        to_terminal = sparse.csr_matrix(
            (np.ones(len(empty)), (empty, np.full(len(empty), terminal))), shape=(size, size)
        )
        return (P_a + to_terminal).tocsr(), R_a

    @property
    def coverage(self) -> float:
        """Tỉ lệ cặp (s,a) có ít nhất một mẫu."""
        return float(np.mean(self.N_sa > 0))
