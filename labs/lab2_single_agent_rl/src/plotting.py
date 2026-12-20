"""Các hàm vẽ đồ thị cho Lab 2. Hàm nào cũng nhận vào `ax` (một ô vẽ của matplotlib)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # Vẽ ra file ảnh, không cần mở cửa sổ.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from labs.lab2_single_agent_rl.src.common import TrainingResult  # noqa: E402
from labs.lab2_single_agent_rl.src.value_iteration import value_error  # noqa: E402

# Mũi tên cho từng hành động, theo đúng thứ tự hành động của từng môi trường.
FROZENLAKE_ARROWS = ("←", "↓", "→", "↑")      # 0=LEFT, 1=DOWN, 2=RIGHT, 3=UP
CLIFFWALKING_ARROWS = ("↑", "→", "↓", "←")    # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT

# Màu cố định cho từng thuật toán, để mọi hình vẽ đều thống nhất.
ALGORITHM_COLORS = {"Q-learning": "tab:purple", "SARSA": "tab:red"}


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Trung bình trượt: điểm thứ i = trung bình của `window` giá trị kết thúc tại i.

    Reward của FrozenLake mỗi episode chỉ là 0 hoặc 1, nên vẽ thô sẽ rất nhiễu.
    Lấy trung bình trên `window` episode gần nhất thì ta được "tỉ lệ thắng gần đây".
    Mảng trả về ngắn hơn mảng gốc (window − 1) phần tử.
    """
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(
    ax: plt.Axes,
    runs_by_label: dict[str, list[TrainingResult]],
    window: int,
    ylabel: str,
    colors: dict[str, str] | None = None,
) -> None:
    """Vẽ learning curve (reward của episode, đã làm mượt) cho nhiều nhóm trên CÙNG một ô.

    runs_by_label: {"Q-learning": [kết quả seed 0, seed 1, ...], "SARSA": [...]}
    Đường đậm = trung bình qua các seed; vùng mờ = ± 1 độ lệch chuẩn giữa các seed.
    """
    for label, runs in runs_by_label.items():
        curves = np.array([moving_average(r.episode_rewards, window) for r in runs])
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        x = np.arange(window, window + len(mean))  # episode tương ứng với mỗi điểm
        color = (colors or {}).get(label)
        ax.plot(x, mean, label=f"{label} ({len(runs)} seeds)", color=color, linewidth=1.5)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)
    ax.set_xlabel("Episode")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_greedy_win_rate(
    ax: plt.Axes,
    runs_by_label: dict[str, list[TrainingResult]],
    colors: dict[str, str] | None = None,
) -> None:
    """Vẽ tỉ lệ thắng của chính sách GREEDY (không khám phá), đo định kỳ trong lúc train."""
    for label, runs in runs_by_label.items():
        x = runs[0].eval_at_episode
        win_rates = np.array([r.eval_win_rate for r in runs])
        mean, std = win_rates.mean(axis=0), win_rates.std(axis=0)
        color = (colors or {}).get(label)
        ax.plot(x, mean, marker=".", label=label, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Tỉ lệ thắng (greedy)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_value_error(
    ax: plt.Axes,
    runs_by_label: dict[str, list[TrainingResult]],
    optimal_values: np.ndarray,
    colors: dict[str, str] | None = None,
) -> None:
    """Vẽ sai số mean_s |max_a Q(s,a) − V*(s)| tại các mốc đánh giá, dùng để kiểm tra Q-table hội tụ.

    V* là đáp án chính xác tính bằng Value Iteration (xem value_iteration.py).
    Đường đi xuống và nằm ngang gần 0 nghĩa là Q-table đã hội tụ về giá trị tối ưu.
    """
    for label, runs in runs_by_label.items():
        x = runs[0].eval_at_episode
        errors = np.array([[value_error(q, optimal_values) for q in r.q_snapshots] for r in runs])
        mean, std = errors.mean(axis=0), errors.std(axis=0)
        color = (colors or {}).get(label)
        ax.plot(x, mean, marker=".", label=label, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)
    ax.set_xlabel("Episode")
    ax.set_ylabel("mean_s |max_a Q(s,a) − V*(s)|")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_policy_grid(
    ax: plt.Axes,
    q_table: np.ndarray,
    n_rows: int,
    n_cols: int,
    special_cells: dict[int, str],
    arrows: tuple[str, ...],
    title: str,
) -> None:
    """Vẽ Q-table dạng lưới: màu = max_a Q(s, a); mũi tên = hành động tốt nhất.

    special_cells: {state: nhãn} cho các ô đặc biệt, ví dụ {5: "H", 15: "G"}.
                   Ô đặc biệt hiển thị nhãn thay cho mũi tên.
    Ô chưa từng được học (mọi Q = 0) thì không vẽ mũi tên.
    """
    best_values = q_table.max(axis=1).reshape(n_rows, n_cols)
    image = ax.imshow(best_values, cmap="Blues")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    for state in range(n_rows * n_cols):
        row, col = divmod(state, n_cols)
        if state in special_cells:
            text = special_cells[state]
        elif np.all(q_table[state] == 0):
            text = ""
        else:
            text = arrows[int(np.argmax(q_table[state]))]
        # Chữ trắng trên ô màu đậm, chữ đen trên ô màu nhạt.
        dark = best_values[row, col] > 0.6 * max(best_values.max(), 1e-9)
        ax.text(col, row, text, ha="center", va="center", fontsize=12,
                color="white" if dark else "black")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def frozenlake_special_cells(desc: np.ndarray) -> dict[int, str]:
    """Lấy vị trí START/HOLE/GOAL từ bản đồ FrozenLake (env.unwrapped.desc)."""
    cells = {}
    flat = [c.decode() for c in desc.flatten()]
    for state, cell in enumerate(flat):
        if cell in ("H", "G"):
            cells[state] = cell
    return cells


def plot_path_on_grid(
    ax: plt.Axes,
    path: list[int],
    n_cols: int,
    label: str,
    color: str,
    offset: float = 0.0,
) -> None:
    """Vẽ một đường đi (danh sách state) lên lưới đã vẽ sẵn."""
    rows = [divmod(s, n_cols)[0] + offset for s in path]
    cols = [divmod(s, n_cols)[1] for s in path]
    ax.plot(cols, rows, "-o", color=color, label=label, linewidth=2, markersize=4)


def save_figure(fig: plt.Figure, path) -> None:
    """Lưu hình ra file rồi đóng hình lại để giải phóng bộ nhớ."""
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
