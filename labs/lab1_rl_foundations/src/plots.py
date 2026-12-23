"""Ba hình của lab. File này chỉ vẽ, không tính toán thuật toán."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from labs.lab1_rl_foundations.src.dynamic_programming import Solution  # noqa: E402


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(returns: np.ndarray, title: str, path: Path, window: int) -> None:
    """Mục 3: reward từng ván và trung bình trượt."""
    episodes = np.arange(1, len(returns) + 1)
    window = min(window, len(returns))
    moving_average = np.convolve(returns, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(episodes, returns, alpha=0.35, label="Reward từng ván")
    ax.plot(episodes[window - 1 :], moving_average, linewidth=2, label=f"Trung bình trượt {window} ván")
    ax.axhline(returns.mean(), color="gray", linestyle="--", label=f"Trung bình {returns.mean():.1f}")
    ax.set(title=title, xlabel="Ván", ylabel="Tổng reward")
    ax.legend()
    _save(fig, path)


def plot_convergence(solutions: dict[str, Solution], path: Path) -> None:
    """Mục 4.4: max|ΔV| giảm dần theo số lần cập nhật V."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, solution in solutions.items():
        x = np.arange(1, len(solution.deltas) + 1)
        ax.semilogy(x, np.maximum(solution.deltas, 1e-16), label=name)
    ax.set(title="Hội tụ của Dynamic Programming", xlabel="Số lần cập nhật V", ylabel="max|ΔV| (thang log)")
    ax.legend()
    _save(fig, path)


def plot_comparison(returns: dict[str, np.ndarray], path: Path) -> None:
    """Mục 4.5: phân bố reward của Random và các policy DP."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(list(returns.values()), showmeans=True)
    ax.set_xticks(range(1, len(returns) + 1), list(returns))
    ax.set(title="CartPole-v1: Random và DP", ylabel="Tổng reward mỗi ván")
    _save(fig, path)
