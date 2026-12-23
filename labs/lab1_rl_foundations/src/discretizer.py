"""Bước 2 (mục 4.2) - Rời rạc hóa: biến S liên tục thành S hữu hạn.

CÔNG THỨC (chia mỗi chiều thành B ô đều nhau, i = 0..3)
    (3)  b_i = floor( (o_i - low_i) / (high_i - low_i) * B ),   cắt vào [0, B-1]
    (4)  s   = b_0*B^3 + b_1*B^2 + b_2*B + b_3
    (5)  |S| = B^4 + 1                      (cộng 1 là trạng thái TERM)

Ví dụ B = 10: ô (5, 5, 9, 5) có mã s = 5595.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class StateDiscretizer:
    """Đổi quan sát liên tục o = (x, ẋ, θ, θ̇) thành mã ô s."""

    def __init__(self, bins: int, bounds: Sequence[tuple[float, float]]) -> None:
        if bins < 2:
            raise ValueError("Cần ít nhất 2 bins cho mỗi chiều.")
        self.bins = bins
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.shape = (bins,) * len(self.bounds)
        # Các vạch chia bên trong; ngoài biên tự rơi vào ô đầu hoặc ô cuối.
        self.edges = [np.linspace(low, high, bins + 1)[1:-1] for low, high in self.bounds]

    @property
    def n_cells(self) -> int:
        return self.bins ** len(self.bounds)

    @property
    def terminal(self) -> int:
        """Mã của TERM, đứng ngay sau ô cuối cùng."""
        return self.n_cells

    @property
    def n_states(self) -> int:
        """Công thức (5)."""
        return self.n_cells + 1

    def encode(self, observations: np.ndarray) -> np.ndarray:
        """Công thức (3) rồi (4). Nhận một quan sát (4,) hoặc cả lô (N, 4)."""
        obs = np.asarray(observations, dtype=np.float64)
        b = [np.searchsorted(edge, obs[..., i], side="right") for i, edge in enumerate(self.edges)]
        return np.ravel_multi_index(b, self.shape)

    def decode(self, state: int) -> tuple[int, ...]:
        """Ngược của (4): mã ô -> (b_0, b_1, b_2, b_3)."""
        return tuple(int(b) for b in np.unravel_index(state, self.shape))
