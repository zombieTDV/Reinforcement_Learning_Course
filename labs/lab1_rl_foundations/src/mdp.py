"""Bước 1 (mục 4.1) - MDP: phát biểu bài toán.

CÔNG THỨC
    (1)  MDP = (S, A, P, R, γ)

         P(s'|s,a) = xác suất tới s' khi làm a ở s,   Σ_s' P(s'|s,a) = 1
         R(s,a)    = reward kỳ vọng khi làm a ở s
         γ         = hệ số chiết khấu, 0 <= γ < 1

    (2)  Trạng thái kết thúc TERM:   P(TERM|TERM,a) = 1,   R(TERM,a) = 0
         nên V(TERM) = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class MDP:
    """MDP hữu hạn. Trạng thái cuối cùng trong bảng luôn là TERM."""

    P: tuple[sparse.csr_matrix, ...]  # P[a][s, s'], mỗi a một ma trận |S| x |S|
    R: np.ndarray  # R[s, a]
    gamma: float

    def __post_init__(self) -> None:
        """Kiểm tra dữ liệu đúng công thức (1) và (2) trước khi tính toán."""
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError(f"gamma phải thuộc [0, 1), nhận {self.gamma}.")
        if self.R.shape != (self.n_states, self.n_actions):
            raise ValueError(f"R phải có shape {(self.n_states, self.n_actions)}, nhận {self.R.shape}.")
        for a, P_a in enumerate(self.P):
            if P_a.shape != (self.n_states, self.n_states):
                raise ValueError(f"P[{a}] phải là ma trận vuông |S| x |S|.")
            if P_a.nnz and P_a.data.min() < 0.0:
                raise ValueError(f"P[{a}] có xác suất âm.")
            if not np.allclose(P_a.sum(axis=1), 1.0, atol=1e-12):
                raise ValueError(f"P[{a}] có hàng không cộng lại bằng 1.")
            if not np.isclose(P_a[self.terminal, self.terminal], 1.0):
                raise ValueError(f"P[{a}]: TERM phải tự quay về chính nó.")
        if np.any(self.R[self.terminal] != 0.0):
            raise ValueError("R(TERM, a) phải bằng 0.")

    @property
    def n_states(self) -> int:
        """|S|, tính cả TERM."""
        return self.P[0].shape[0]

    @property
    def n_actions(self) -> int:
        """|A|."""
        return len(self.P)

    @property
    def terminal(self) -> int:
        return self.n_states - 1
