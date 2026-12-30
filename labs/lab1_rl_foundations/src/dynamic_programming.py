"""Bước 4 (mục 4.4) - Dynamic Programming: từ P̂, R̂ tính V, Q rồi suy ra π*.

CÔNG THỨC
    (8)   Q(s,a) = R(s,a) + γ Σ_s' P(s'|s,a) V(s')         giá trị của từng hành động
    (9)   π(s)   = argmax_a Q(s,a)                         chọn hành động tốt nhất

    Value Iteration - lặp phương trình Bellman tối ưu:
    (10)  V_{k+1}(s) = max_a Q_k(s,a),   dừng khi  max_s |V_{k+1}(s) - V_k(s)| < ε

    Policy Iteration - lặp hai bước tới khi π không đổi:
    (11)  Evaluation:   V(s) = R(s,π(s)) + γ Σ_s' P(s'|s,π(s)) V(s')
                        "iterative": lặp (11) tới khi thay đổi < ε
                        "exact":     giải hệ (I - γ P_π) V = R_π
    (12)  Improvement:  π_mới(s) = argmax_a Q(s,a)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from labs.lab1_rl_foundations.src.mdp import MDP


@dataclass(frozen=True)
class Solution:
    """Kết quả của một thuật toán DP."""

    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray
    iterations: int  # VI: số lần cập nhật V;  PI: số vòng Evaluation + Improvement
    deltas: list[float]  # max|ΔV| của từng lần cập nhật V
    converged: bool


class DPSolver(ABC):
    """Phần chung của hai thuật toán: công thức (8) và (9)."""

    def __init__(self, mdp: MDP, epsilon: float) -> None:
        if epsilon <= 0.0:
            raise ValueError("epsilon phải dương.")
        self.mdp = mdp
        self.epsilon = epsilon

    def q_values(self, V: np.ndarray) -> np.ndarray:
        """Công thức (8). `P_a @ V` chính là Σ_s' P(s'|s,a) V(s') cho mọi s."""
        expected_next = np.column_stack([P_a @ V for P_a in self.mdp.P])
        return self.mdp.R + self.mdp.gamma * expected_next

    @staticmethod
    def greedy(Q: np.ndarray) -> np.ndarray:
        """Công thức (9)."""
        return np.argmax(Q, axis=1)

    @abstractmethod
    def solve(self) -> Solution:
        """Tìm V*, Q*, π*."""


class ValueIteration(DPSolver):
    """Công thức (10): cập nhật V bằng max Q cho tới khi V gần như không đổi."""

    def __init__(self, mdp: MDP, epsilon: float = 1e-6, max_iterations: int = 10_000) -> None:
        super().__init__(mdp, epsilon)
        self.max_iterations = max_iterations

    def solve(self) -> Solution:
        V = np.zeros(self.mdp.n_states)
        deltas: list[float] = []
        converged = False
        while not converged and len(deltas) < self.max_iterations:
            V_new = self.q_values(V).max(axis=1)  # (10)
            deltas.append(float(np.abs(V_new - V).max()))
            V = V_new
            converged = deltas[-1] < self.epsilon

        Q = self.q_values(V)
        return Solution(V, Q, self.greedy(Q), len(deltas), deltas, converged)


class PolicyIteration(DPSolver):
    """Công thức (11) và (12): chấm điểm π, cải thiện π, lặp tới khi π ổn định."""

    def __init__(
        self,
        mdp: MDP,
        epsilon: float = 1e-7,
        evaluation: Literal["iterative", "exact"] = "iterative",
        max_iterations: int = 200,
        max_sweeps: int = 20_000,
    ) -> None:
        super().__init__(mdp, epsilon)
        if evaluation not in ("iterative", "exact"):
            raise ValueError(f"evaluation không hợp lệ: {evaluation!r}.")
        self.evaluation = evaluation
        self.max_iterations = max_iterations
        self.max_sweeps = max_sweeps

    def solve(self) -> Solution:
        policy = np.zeros(self.mdp.n_states, dtype=np.int64)
        V = np.zeros(self.mdp.n_states)
        deltas: list[float] = []
        stable = False
        iterations = 0
        while not stable and iterations < self.max_iterations:
            V, evaluated = self.evaluate(policy, V, deltas)
            new_policy = self.improve(policy, V)
            stable = evaluated and np.array_equal(new_policy, policy)
            policy = new_policy
            iterations += 1
        return Solution(V, self.q_values(V), policy, iterations, deltas, stable)

    def evaluate(self, policy: np.ndarray, V: np.ndarray, deltas: list[float]) -> tuple[np.ndarray, bool]:
        """Công thức (11). Trả về V của π và cờ hội tụ; ghi max|ΔV| vào `deltas`."""
        P_pi, R_pi = self._fix_policy(policy)

        if self.evaluation == "exact":
            identity = sparse.identity(self.mdp.n_states, format="csc")
            V_new = spsolve((identity - self.mdp.gamma * P_pi).tocsc(), R_pi)
            deltas.append(float(np.abs(V_new - V).max()))
            return V_new, True

        for _ in range(self.max_sweeps):
            V_new = R_pi + self.mdp.gamma * (P_pi @ V)
            deltas.append(float(np.abs(V_new - V).max()))
            V = V_new
            if deltas[-1] < self.epsilon:
                return V, True
        return V, False

    def improve(self, policy: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Công thức (12). Chỉ đổi hành động khi tốt hơn hẳn, để không lặp mãi khi hai Q bằng nhau."""
        Q = self.q_values(V)
        rows = np.arange(self.mdp.n_states)
        best = self.greedy(Q)
        return np.where(Q[rows, best] - Q[rows, policy] > 1e-12, best, policy)

    def _fix_policy(self, policy: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
        """Cố định a = π(s): lấy hàng P(·|s,π(s)) và R(s,π(s))."""
        rows = np.arange(self.mdp.n_states)
        P_pi = sum(sparse.diags((policy == a).astype(float)) @ P_a for a, P_a in enumerate(self.mdp.P))
        return P_pi.tocsr(), self.mdp.R[rows, policy]
