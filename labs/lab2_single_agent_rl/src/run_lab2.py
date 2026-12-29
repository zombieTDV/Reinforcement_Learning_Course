"""Chạy toàn bộ thí nghiệm của Lab 2, rồi lưu hình và số liệu.

Cách chạy (từ thư mục gốc của repo):
    python -m labs.lab2_single_agent_rl.src.run_lab2                # bản đầy đủ (vài phút)
    python -m labs.lab2_single_agent_rl.src.run_lab2 --quick        # chạy thử nhanh (~30 giây)
    python -m labs.lab2_single_agent_rl.src.run_lab2 --with-8x8     # thêm bản đồ 8x8 (~15 phút)

Các thí nghiệm:
    EXP 1 (Bài 1): Q-learning trên FrozenLake 4x4, gồm learning curve, tỉ lệ thắng, hội tụ Q-table, chính sách.
    EXP 2 (Bài 2): Q-learning và SARSA trên CÙNG biểu đồ, với is_slippery = False và True.
    EXP 3 (Bài 2): Thay đổi epsilon decay rồi so sánh.
    EXP 4 (Bài 2): Vì sao SARSA "an toàn" hơn, minh họa trên CliffWalking (giống hình ví dụ trong đề).
    EXP 5 (tùy chọn): Q-learning và SARSA trên FrozenLake 8x8 trơn trượt.

Kết quả được lưu vào:
    labs/lab2_single_agent_rl/experiments/lab2_td_control/runs/<thời gian>_<tên>/
        plots/        các hình .png
        results/      summary.json (số liệu) + q_tables.npz (Q-table đã học)
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from labs.lab2_single_agent_rl.src.common import (
    TrainConfig,
    TrainingResult,
    make_cliffwalking,
    make_frozenlake,
)
from labs.lab2_single_agent_rl.src.evaluation import evaluate_greedy_policy, greedy_path
from labs.lab2_single_agent_rl.src.plotting import (
    ALGORITHM_COLORS,
    CLIFFWALKING_ARROWS,
    FROZENLAKE_ARROWS,
    frozenlake_special_cells,
    moving_average,
    plot_greedy_win_rate,
    plot_learning_curves,
    plot_path_on_grid,
    plot_policy_grid,
    plot_value_error,
    save_figure,
)
from labs.lab2_single_agent_rl.src.q_learning import train_q_learning
from labs.lab2_single_agent_rl.src.sarsa import train_sarsa
from labs.lab2_single_agent_rl.src.value_iteration import optimal_state_values, value_error

LAB_DIR = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = LAB_DIR / "experiments" / "lab2_td_control" / "runs"

ALGORITHMS = {"Q-learning": train_q_learning, "SARSA": train_sarsa}

# Siêu tham số chung cho FrozenLake 4x4 (đã giải thích trong common.TrainConfig).
FROZENLAKE_CONFIG = TrainConfig(
    episodes=20_000,
    alpha=0.1,
    gamma=0.99,
    epsilon_start=1.0,       # đề yêu cầu ε = 1.0 lúc đầu
    epsilon_min=0.01,
    epsilon_decay=0.9995,    # ε chạm 0.01 sau khoảng 9 200 episode
    eval_every=500,
    eval_episodes=200,
)

# Các mức epsilon decay để so sánh trong EXP 3.
EPSILON_DECAYS = (0.99, 0.999, 0.9995, 0.9999)

# CliffWalking: giữ ε CỐ ĐỊNH = 0.1 (epsilon_decay = 1.0), giống ví dụ kinh điển của Sutton & Barto.
# Giữ ε cố định để thấy rõ ảnh hưởng của việc "vẫn còn khám phá" lên đường đi mà mỗi thuật toán chọn.
CLIFF_CONFIG = TrainConfig(
    episodes=500,
    alpha=0.5,
    gamma=1.0,
    epsilon_start=0.1,
    epsilon_min=0.1,
    epsilon_decay=1.0,
    eval_every=50,
    eval_episodes=1,         # CliffWalking tất định nên đánh giá greedy 1 lần là đủ
)

# FrozenLake 8x8: nhiều trạng thái hơn nên cần nhiều episode hơn và giảm ε chậm hơn.
#   γ = 0.995: đường đi dài hơn 4x4, γ = 0.99 coi nhẹ GOAL ở xa quá mức.
#   α giảm từ 0.1 xuống 0.005 ở episode cuối, để Q-table bớt dao động và chính sách ổn định.
FROZENLAKE_8X8_CONFIG = replace(
    FROZENLAKE_CONFIG, episodes=100_000, gamma=0.995, epsilon_decay=0.99995, eval_every=2_500,
    alpha_min=0.005, alpha_decay=0.05 ** (1 / 100_000),
)

FINAL_EVAL_EPISODES = 1_000   # số episode dùng để đánh giá chính sách greedy cuối cùng
SMOOTH_WINDOW = 500           # cửa sổ trung bình trượt khi vẽ learning curve FrozenLake


# =============================================================================
# Hàm tiện ích: train nhiều seed, tóm tắt kết quả
# =============================================================================

def train_many_seeds(
    algorithm: str,
    make_env: Callable,
    config: TrainConfig,
    seeds: list[int],
) -> list[TrainingResult]:
    """Huấn luyện `algorithm` một lần cho mỗi seed. Mỗi seed dùng env train và env eval riêng."""
    # Mỗi seed độc lập (rng và env riêng) nên chạy song song không làm đổi kết quả.
    # Chừa lại vài nhân CPU để máy không bị quá tải.
    workers = min(len(seeds), max(1, (os.cpu_count() or 1) // 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(ALGORITHMS[algorithm], make_env(), replace(config, seed=seed), make_env())
            for seed in seeds
        ]
        runs = [future.result() for future in futures]
    print(f"    {algorithm:<10} seeds={seeds}  xong", flush=True)
    return runs


def summarize_runs(
    runs: list[TrainingResult], make_env: Callable, optimal_values: np.ndarray | None = None
) -> dict:
    """Tóm tắt kết quả nhiều seed thành vài con số để báo cáo.

    final_greedy_win_rate:      tỉ lệ thắng khi chạy chính sách greedy (argmax Q) trong
                                FINAL_EVAL_EPISODES episode, đo SAU khi train xong.
    train_success_last_1000:    tỉ lệ thắng trong 1000 episode CUỐI CÙNG LÚC TRAIN
                                (vẫn còn ε-greedy, tức là hiệu quả "trong lúc học").
    train_mean_reward_last_100: reward trung bình 100 episode train cuối (dùng cho CliffWalking).
    train_total_falls:          tổng số lần rơi hố/vực trong suốt quá trình train.
    final_value_error:          mean_s |max_a Q(s,a) − V*(s)| sau khi train (nếu có V*).
    """
    final = [
        evaluate_greedy_policy(make_env(), r.q_table, FINAL_EVAL_EPISODES, seed=99_999)
        for r in runs
    ]
    win_rates = np.array([m["win_rate"] for m in final])
    summary = {
        "seeds": [r.config.seed for r in runs],
        "final_greedy_win_rate_mean": float(win_rates.mean()),
        "final_greedy_win_rate_std": float(win_rates.std()),
        "final_greedy_win_rate_per_seed": win_rates.round(4).tolist(),
        "final_greedy_mean_length": float(np.mean([m["mean_length"] for m in final])),
        "train_success_last_1000": float(np.mean([(r.episode_rewards[-1000:] > 0).mean() for r in runs])),
        "train_mean_reward_last_100": float(np.mean([r.episode_rewards[-100:].mean() for r in runs])),
        "train_total_falls_mean": float(np.mean([r.episode_fell.sum() for r in runs])),
        "final_epsilon": float(runs[0].epsilons[-1]),
    }
    if optimal_values is not None:
        summary["final_value_error_mean"] = float(
            np.mean([value_error(r.q_table, optimal_values) for r in runs]))
    return summary


def frozenlake_optimal_values(map_name: str, slippery: bool, gamma: float) -> np.ndarray:
    """V* của FrozenLake (đáp án chuẩn từ Value Iteration), dùng để kiểm tra hội tụ."""
    return optimal_state_values(make_frozenlake(map_name, slippery), gamma)


def frozenlake_factory(map_name: str, slippery: bool) -> Callable:
    """Trả về một hàm không tham số, mỗi lần gọi tạo một env FrozenLake mới."""
    return partial(make_frozenlake, map_name, slippery)


# =============================================================================
# EXP 1 + EXP 2: Q-learning và SARSA trên FrozenLake 4x4
# =============================================================================

def run_frozenlake_4x4(seeds: list[int], config: TrainConfig) -> dict:
    """Train cả 2 thuật toán × 2 chế độ slippery. Kết quả dùng chung cho EXP 1, EXP 2 và EXP 3.

    Trả về: {(slippery, algorithm): [TrainingResult của từng seed]}
    """
    runs = {}
    for slippery in (False, True):
        for algorithm in ALGORITHMS:
            print(f"  FrozenLake 4x4  is_slippery={slippery}  {algorithm}")
            runs[(slippery, algorithm)] = train_many_seeds(
                algorithm, frozenlake_factory("4x4", slippery), config, seeds
            )
    return runs


def plot_exp1_q_learning(runs: dict, plots_dir: Path) -> dict:
    """EXP 1 (Bài 1): learning curve, tỉ lệ thắng, hội tụ Q-table và chính sách học được của Q-learning."""
    fig, axes = plt.subplots(2, 4, figsize=(22, 9))
    extra = {}
    for row, slippery in enumerate((False, True)):
        q_runs = runs[(slippery, "Q-learning")]
        tag = f"is_slippery={slippery}"

        # (1) Learning curve: tỉ lệ thắng trong lúc train (ε-greedy), đã làm mượt.
        plot_learning_curves(axes[row, 0], {"Q-learning": q_runs}, SMOOTH_WINDOW,
                             f"Tỉ lệ thắng lúc train (TB trượt {SMOOTH_WINDOW})", ALGORITHM_COLORS)
        ax_eps = axes[row, 0].twinx()  # vẽ thêm ε trên trục phải để thấy ε giảm dần
        ax_eps.plot(q_runs[0].epsilons, color="gray", linestyle="--", linewidth=1)
        ax_eps.set_ylabel("ε (nét đứt)", color="gray")
        axes[row, 0].set_title(f"Q-learning: learning curve ({tag})")

        # (2) Tỉ lệ thắng của chính sách greedy theo số episode.
        plot_greedy_win_rate(axes[row, 1], {"Q-learning": q_runs}, ALGORITHM_COLORS)
        axes[row, 1].set_title(f"Tỉ lệ thắng greedy theo episode ({tag})")

        # (3) Q-table hội tụ: sai số so với V* (Value Iteration) giảm dần về gần 0.
        v_star = frozenlake_optimal_values("4x4", slippery, q_runs[0].config.gamma)
        plot_value_error(axes[row, 2], {"Q-learning": q_runs}, v_star, ALGORITHM_COLORS)
        axes[row, 2].set_title(f"Hội tụ Q-table: sai số so với V* ({tag})")
        extra[f"V*_{tag}"] = v_star.round(4).tolist()

        # (4) Q-table dạng lưới: màu = max Q, mũi tên = hành động tốt nhất (seed đầu tiên).
        env = make_frozenlake("4x4", slippery)
        plot_policy_grid(axes[row, 3], q_runs[0].q_table, 4, 4,
                         frozenlake_special_cells(env.unwrapped.desc), FROZENLAKE_ARROWS,
                         f"Q-values & hành động tốt nhất ({tag})")

        # Với môi trường không trơn, in luôn đường đi greedy, tức là "đường đi tối ưu" agent học được.
        if not slippery:
            path = greedy_path(env, q_runs[0].q_table)
            extra["greedy_path_not_slippery"] = path
            plot_path_on_grid(axes[row, 3], path, 4, "đường đi greedy", "orange")
            axes[row, 3].legend(loc="lower left", fontsize=8)

    save_figure(fig, plots_dir / "exp1_q_learning.png")
    return extra


def plot_exp2_comparison(runs: dict, plots_dir: Path) -> None:
    """EXP 2 (Bài 2): learning curve của Q-learning và SARSA trên CÙNG biểu đồ."""
    fig, axes = plt.subplots(2, 4, figsize=(24, 9))
    for row, slippery in enumerate((False, True)):
        both = {algo: runs[(slippery, algo)] for algo in ALGORITHMS}
        tag = f"is_slippery={slippery}"

        plot_learning_curves(axes[row, 0], both, SMOOTH_WINDOW,
                             f"Tỉ lệ thắng lúc train (TB trượt {SMOOTH_WINDOW})", ALGORITHM_COLORS)
        axes[row, 0].set_title(f"Learning curve: Q-learning vs SARSA ({tag})")

        plot_greedy_win_rate(axes[row, 1], both, ALGORITHM_COLORS)
        axes[row, 1].set_title(f"Tỉ lệ thắng greedy ({tag})")

        # Tỉ lệ rơi hố mỗi episode lúc train: thước đo "an toàn" trong lúc học.
        for algo, algo_runs in both.items():
            falls = np.array([moving_average(r.episode_fell.astype(float), SMOOTH_WINDOW)
                              for r in algo_runs]).mean(axis=0)
            axes[row, 2].plot(np.arange(SMOOTH_WINDOW, SMOOTH_WINDOW + len(falls)), falls,
                              label=algo, color=ALGORITHM_COLORS[algo])
        axes[row, 2].set_title(f"Tỉ lệ rơi hố lúc train ({tag})")
        axes[row, 2].set_xlabel("Episode")
        axes[row, 2].set_ylabel(f"Tỉ lệ rơi hố (TB trượt {SMOOTH_WINDOW})")
        axes[row, 2].grid(alpha=0.3)
        axes[row, 2].legend()

        # Hội tụ của 2 thuật toán so với V*. SARSA học giá trị của chính sách ε-greedy
        # nên có thể hội tụ về giá trị thấp hơn V* một chút khi ε chưa bằng 0.
        v_star = frozenlake_optimal_values("4x4", slippery, both["Q-learning"][0].config.gamma)
        plot_value_error(axes[row, 3], both, v_star, ALGORITHM_COLORS)
        axes[row, 3].set_title(f"Sai số so với V* ({tag})")
    save_figure(fig, plots_dir / "exp2_qlearning_vs_sarsa.png")

    # Chính sách học được của 2 thuật toán khi is_slippery=True, vẽ cạnh nhau.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    cells = frozenlake_special_cells(make_frozenlake("4x4", True).unwrapped.desc)
    for ax, algo in zip(axes, ALGORITHMS):
        plot_policy_grid(ax, runs[(True, algo)][0].q_table, 4, 4, cells, FROZENLAKE_ARROWS,
                         f"{algo}: chính sách học được (is_slippery=True)")
    save_figure(fig, plots_dir / "exp2_policies_slippery.png")


# =============================================================================
# EXP 3: Thay đổi epsilon decay
# =============================================================================

def run_epsilon_decay_sweep(seeds: list[int], config: TrainConfig, reuse: dict) -> dict:
    """Train cả 2 thuật toán với từng mức epsilon decay trên FrozenLake 4x4 trơn trượt.

    reuse: kết quả của EXP 2. Mức decay trùng với config gốc thì dùng lại, không train lại.
    Trả về: {(decay, algorithm): [TrainingResult]}
    """
    runs = {}
    for decay in EPSILON_DECAYS:
        for algorithm in ALGORITHMS:
            if decay == config.epsilon_decay:
                runs[(decay, algorithm)] = reuse[(True, algorithm)]
                continue
            print(f"  epsilon_decay={decay}  {algorithm}")
            runs[(decay, algorithm)] = train_many_seeds(
                algorithm, frozenlake_factory("4x4", True),
                replace(config, epsilon_decay=decay), seeds,
            )
    return runs


def plot_exp3_epsilon_decay(runs: dict, summaries: dict, plots_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    decay_colors = dict(zip(EPSILON_DECAYS, ("tab:red", "tab:orange", "tab:green", "tab:blue")))

    # (1) Lịch giảm ε của từng mức decay.
    for decay in EPSILON_DECAYS:
        axes[0].plot(runs[(decay, "Q-learning")][0].epsilons,
                     label=f"decay={decay}", color=decay_colors[decay])
    axes[0].set_title("Lịch giảm ε theo episode")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("ε")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # (2), (3) Learning curve của từng thuật toán theo từng mức decay.
    for ax, algo in zip(axes[1:3], ALGORITHMS):
        by_decay = {f"decay={d}": runs[(d, algo)] for d in EPSILON_DECAYS}
        colors = {f"decay={d}": decay_colors[d] for d in EPSILON_DECAYS}
        plot_learning_curves(ax, by_decay, SMOOTH_WINDOW,
                             f"Tỉ lệ thắng lúc train (TB trượt {SMOOTH_WINDOW})", colors)
        ax.set_title(f"{algo}: ảnh hưởng của epsilon decay (is_slippery=True)")

    # (4) Tỉ lệ thắng greedy CUỐI CÙNG: cột nhóm theo decay.
    x = np.arange(len(EPSILON_DECAYS))
    width = 0.38
    for i, algo in enumerate(ALGORITHMS):
        means = [summaries[f"decay={d}"][algo]["final_greedy_win_rate_mean"] for d in EPSILON_DECAYS]
        stds = [summaries[f"decay={d}"][algo]["final_greedy_win_rate_std"] for d in EPSILON_DECAYS]
        axes[3].bar(x + (i - 0.5) * width, means, width, yerr=stds, capsize=4,
                    label=algo, color=ALGORITHM_COLORS[algo])
    axes[3].set_xticks(x)
    axes[3].set_xticklabels([str(d) for d in EPSILON_DECAYS])
    axes[3].set_xlabel("epsilon_decay")
    axes[3].set_ylabel(f"Tỉ lệ thắng greedy ({FINAL_EVAL_EPISODES} episode)")
    axes[3].set_title("Chính sách cuối cùng theo epsilon decay")
    axes[3].set_ylim(0, 1)
    axes[3].grid(alpha=0.3, axis="y")
    axes[3].legend()
    save_figure(fig, plots_dir / "exp3_epsilon_decay.png")


# =============================================================================
# EXP 4: CliffWalking, minh họa vì sao SARSA "an toàn" hơn
# =============================================================================

def run_cliff(seeds: list[int], config: TrainConfig) -> dict:
    runs = {}
    for algorithm in ALGORITHMS:
        print(f"  CliffWalking  {algorithm}")
        runs[algorithm] = train_many_seeds(algorithm, make_cliffwalking, config, seeds)
    return runs


def plot_exp4_cliff(runs: dict, plots_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(22, 5), gridspec_kw={"width_ratios": [1, 1, 1.6]})

    # (1) Tổng reward mỗi episode lúc train, cùng dạng với hình ví dụ trong đề.
    plot_learning_curves(axes[0], runs, 10, "Tổng reward mỗi episode (TB trượt 10)", ALGORITHM_COLORS)
    axes[0].set_ylim(-150, 0)
    axes[0].set_title("CliffWalking: reward lúc train (ε = 0.1 cố định)")

    # (2) Số lần rơi vực mỗi episode lúc train.
    for algo, algo_runs in runs.items():
        falls = np.array([moving_average(r.episode_fell.astype(float), 10) for r in algo_runs]).mean(axis=0)
        axes[1].plot(np.arange(10, 10 + len(falls)), falls, label=algo, color=ALGORITHM_COLORS[algo])
    axes[1].set_title("Số lần rơi vực mỗi episode lúc train")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Số lần rơi (TB trượt 10)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # (3) Đường đi greedy của 2 thuật toán trên lưới 4x12 (seed đầu tiên).
    # Ô 37..46 (hàng cuối, trừ 2 đầu) là vực; ô 36 = START, ô 47 = GOAL.
    cells = {s: "C" for s in range(37, 47)}
    cells[36], cells[47] = "S", "G"
    plot_policy_grid(axes[2], runs["SARSA"][0].q_table, 4, 12, cells, CLIFFWALKING_ARROWS,
                     "Đường đi greedy (nền + mũi tên: Q-table của SARSA)")
    paths = {}
    for i, algo in enumerate(ALGORITHMS):
        path = greedy_path(make_cliffwalking(), runs[algo][0].q_table)
        paths[algo] = path
        plot_path_on_grid(axes[2], path, 12, f"{algo} ({len(path) - 1} bước)",
                          ALGORITHM_COLORS[algo], offset=(i - 0.5) * 0.15)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=9)
    save_figure(fig, plots_dir / "exp4_cliffwalking_safety.png")
    return {f"greedy_path_{algo}": p for algo, p in paths.items()}


# =============================================================================
# EXP 5 (tùy chọn): FrozenLake 8x8
# =============================================================================

def run_and_plot_8x8(seeds: list[int], config: TrainConfig, plots_dir: Path) -> tuple[dict, dict]:
    runs = {}
    for algorithm in ALGORITHMS:
        print(f"  FrozenLake 8x8  is_slippery=True  {algorithm}")
        runs[algorithm] = train_many_seeds(algorithm, frozenlake_factory("8x8", True), config, seeds)

    fig, axes = plt.subplots(1, 4, figsize=(26, 6))
    plot_learning_curves(axes[0], runs, 2_000, "Tỉ lệ thắng lúc train (TB trượt 2000)", ALGORITHM_COLORS)
    axes[0].set_title("FrozenLake 8x8 (is_slippery=True): learning curve")
    plot_greedy_win_rate(axes[1], runs, ALGORITHM_COLORS)
    axes[1].set_title("Tỉ lệ thắng greedy theo episode")
    cells = frozenlake_special_cells(make_frozenlake("8x8", True).unwrapped.desc)
    for ax, algo in zip(axes[2:], ALGORITHMS):
        plot_policy_grid(ax, runs[algo][0].q_table, 8, 8, cells, FROZENLAKE_ARROWS,
                         f"{algo}: Q-values & hành động tốt nhất")
    save_figure(fig, plots_dir / "exp5_frozenlake_8x8.png")

    v_star = frozenlake_optimal_values("8x8", True, config.gamma)
    summaries = {algo: summarize_runs(r, frozenlake_factory("8x8", True), v_star)
                 for algo, r in runs.items()}
    return runs, summaries


# =============================================================================
# main
# =============================================================================

def print_table(title: str, summaries: dict) -> None:
    """In bảng tóm tắt ra màn hình."""
    print(f"\n{title}")
    print(f"  {'nhóm':<26}{'algo':<12}{'greedy win':>14}{'train win(1k)':>15}{'falls/run':>11}"
          f"{'len':>7}{'|V-V*|':>9}")
    for group, by_algo in summaries.items():
        for algo, s in by_algo.items():
            win = f"{s['final_greedy_win_rate_mean']:.3f}±{s['final_greedy_win_rate_std']:.3f}"
            print(f"  {group:<26}{algo:<12}{win:>14}{s['train_success_last_1000']:>15.3f}"
                  f"{s['train_total_falls_mean']:>11.0f}{s['final_greedy_mean_length']:>7.1f}"
                  f"{s.get('final_value_error_mean', float('nan')):>9.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2: Q-learning và SARSA trên FrozenLake")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--quick", action="store_true", help="chạy thử: ít episode, 2 seed")
    parser.add_argument("--with-8x8", action="store_true", help="thêm EXP 5 trên bản đồ 8x8 (chậm)")
    parser.add_argument("--only-8x8", action="store_true", help="chỉ chạy EXP 5")
    args = parser.parse_args()

    frozen_config, cliff_config, big_config = FROZENLAKE_CONFIG, CLIFF_CONFIG, FROZENLAKE_8X8_CONFIG
    seeds = args.seeds
    if args.quick:
        seeds = seeds[:2]
        frozen_config = replace(frozen_config, episodes=3_000, epsilon_decay=0.998, eval_every=500)
        cliff_config = replace(cliff_config, episodes=200)
        big_config = replace(big_config, episodes=5_000, epsilon_decay=0.999, eval_every=1_000,
                             alpha_decay=0.05 ** (1 / 5_000))

    run_name = "lab2_quick" if args.quick else f"lab2_seeds{len(seeds)}"
    if args.only_8x8:
        run_name += "_8x8"
    run_dir = OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S}_{run_name}"
    plots_dir, results_dir = run_dir / "plots", run_dir / "results"
    plots_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)

    summary = {
        "run_dir": str(run_dir),
        "seeds": seeds,
        "configs": {},
    }
    q_tables = {}

    if not args.only_8x8:
        summary["configs"].update(frozenlake_4x4=asdict(frozen_config), cliffwalking=asdict(cliff_config))
        print("EXP 1 + 2: Q-learning & SARSA trên FrozenLake 4x4")
        runs_4x4 = run_frozenlake_4x4(seeds, frozen_config)
        summary["exp1"] = plot_exp1_q_learning(runs_4x4, plots_dir)
        plot_exp2_comparison(runs_4x4, plots_dir)
        summary["exp2"] = {
            f"is_slippery={slip}": {
                algo: summarize_runs(runs_4x4[(slip, algo)], frozenlake_factory("4x4", slip),
                                     frozenlake_optimal_values("4x4", slip, frozen_config.gamma))
                for algo in ALGORITHMS
            }
            for slip in (False, True)
        }
        for (slip, algo), runs in runs_4x4.items():
            q_tables[f"frozenlake4x4_slippery{slip}_{algo}"] = np.stack([r.q_table for r in runs])

        print("EXP 3: epsilon decay")
        runs_decay = run_epsilon_decay_sweep(seeds, frozen_config, runs_4x4)
        summary["exp3"] = {
            f"decay={decay}": {
                algo: summarize_runs(runs_decay[(decay, algo)], frozenlake_factory("4x4", True),
                                     frozenlake_optimal_values("4x4", True, frozen_config.gamma))
                for algo in ALGORITHMS
            }
            for decay in EPSILON_DECAYS
        }
        plot_exp3_epsilon_decay(runs_decay, summary["exp3"], plots_dir)

        print("EXP 4: CliffWalking")
        runs_cliff = run_cliff(seeds, cliff_config)
        summary["exp4"] = {"CliffWalking": {algo: summarize_runs(r, make_cliffwalking)
                                            for algo, r in runs_cliff.items()}}
        summary["exp4"]["paths"] = plot_exp4_cliff(runs_cliff, plots_dir)
        for algo, runs in runs_cliff.items():
            q_tables[f"cliffwalking_{algo}"] = np.stack([r.q_table for r in runs])

    if args.with_8x8 or args.only_8x8:
        print("EXP 5: FrozenLake 8x8")
        summary["configs"]["frozenlake_8x8"] = asdict(big_config)
        runs_8x8, summary["exp5"] = run_and_plot_8x8(seeds, big_config, plots_dir)
        for algo, runs in runs_8x8.items():
            q_tables[f"frozenlake8x8_slipperyTrue_{algo}"] = np.stack([r.q_table for r in runs])

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    np.savez(results_dir / "q_tables.npz", **q_tables)

    if not args.only_8x8:
        print_table("EXP 2: Q-learning vs SARSA (FrozenLake 4x4)", summary["exp2"])
        print_table("EXP 3: epsilon decay (FrozenLake 4x4, is_slippery=True)", summary["exp3"])
        print_table("EXP 4: CliffWalking (ε = 0.1 cố định)",
                    {"CliffWalking": summary["exp4"]["CliffWalking"]})
        for algo, s in summary["exp4"]["CliffWalking"].items():
            print(f"    {algo}: reward TB 100 episode train cuối = {s['train_mean_reward_last_100']:.1f}")
    if args.with_8x8 or args.only_8x8:
        print_table("EXP 5: FrozenLake 8x8 (is_slippery=True)", {"8x8": summary["exp5"]})
    print(f"\nĐã lưu kết quả vào: {run_dir}")


if __name__ == "__main__":
    main()
