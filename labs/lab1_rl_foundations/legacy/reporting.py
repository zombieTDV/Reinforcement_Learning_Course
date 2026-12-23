"""Reward summaries, plots and compact machine-readable run artifacts."""

import csv
import io
from pathlib import Path

import matplotlib
import numpy as np

from labs.lab1_rl_foundations.legacy.discretized_mdp import CartPoleDiscretizer
from src.utils.run_logger import write_text

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "cartpole_random": "Random",
    "mountaincar_random": "Random",
    "value_iteration": "Value Iteration",
    "policy_iteration": "Policy Iteration",
}
COLORS = {
    "cartpole_random": "#526780",
    "mountaincar_random": "#526780",
    "value_iteration": "#007c78",
    "policy_iteration": "#b35425",
}


def reward_stats(rows):
    rewards = np.array([row["reward"] for row in rows])
    split = max(1, len(rewards) // 2)
    return {
        "episodes": len(rewards),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "median_reward": float(np.median(rewards)),
        "p10_reward": float(np.quantile(rewards, 0.1)),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "first_half_mean": float(rewards[:split].mean()),
        "second_half_mean": float(rewards[split:].mean()) if split < len(rewards) else None,
        "terminated_episodes": sum(row["terminated"] for row in rows),
        "truncated_episodes": sum(row["truncated"] for row in rows),
    }


def moving_average(rewards, window):
    size = min(window, len(rewards))
    return np.arange(size, len(rewards) + 1), np.convolve(rewards, np.ones(size) / size, mode="valid")


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_baseline(rows, window, title, path, *, seed_count=1):
    rewards = [row["reward"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    label = "Episode return" if seed_count == 1 else f"Episode mean across {seed_count} seeds"
    ax.plot(range(1, len(rewards) + 1), rewards, alpha=0.35, label=label)
    x, y = moving_average(rewards, window)
    ax.plot(x, y, color=COLORS["cartpole_random"], label=f"Moving average (up to {window})")
    ax.set(title=f"{title} · Random baseline", xlabel="Episode", ylabel="Return")
    ax.grid(alpha=0.2)
    ax.legend()
    _save(fig, path)


def plot_returns(history, window, directory: Path):
    for name, title in (("cartpole_random", "CartPole-v1"), ("mountaincar_random", "MountainCar-v0")):
        plot_baseline(history[name], window, title, directory / f"{name}.png")

    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for name in ("cartpole_random", "value_iteration", "policy_iteration"):
        rewards = [row["reward"] for row in history[name]]
        x, y = moving_average(rewards, window)
        style = "--" if name == "policy_iteration" else "-"
        ax.plot(x, y, style, color=COLORS[name], label=LABELS[name])
    ax.set(title="CartPole-v1 · Fixed policy evaluation", xlabel="Episode", ylabel="Smoothed return")
    ax.grid(alpha=0.2)
    ax.legend()
    _save(fig, directory / "cartpole_comparison.png")


def plot_convergence(plans, tolerance, directory):
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for name, plan in plans.items():
        trace = plan["trace"]
        ax.loglog([p["backups"] for p in trace], [max(1e-15, p["residual"]) for p in trace],
                  color=COLORS[name], label=LABELS[name])
    ax.axhline(tolerance, color="#777777", linestyle=":", label="Tolerance")
    ax.set(title="CartPole-v1 · DP convergence", xlabel="Action-value backups",
           ylabel="Bellman optimality residual")
    ax.grid(alpha=0.2)
    ax.legend()
    _save(fig, directory / "dp_convergence.png")


def save_empirical_model(path, discretizer, model):
    pairs = sorted(model.counts)
    edges = [(state, action, successor, count, model.continuation_counts.get(
        (state, action), {},
    ).get(successor, 0)) for state, action in pairs
        for successor, count in sorted(model.transitions[state, action].items())]
    pair_index = np.asarray(pairs, dtype=np.int64)
    edge_array = np.asarray(edges, dtype=np.int64)
    totals = np.asarray([model.counts[pair] for pair in pairs], dtype=np.int64)
    denominator = np.asarray([model.counts[state, action]
                              for state, action in edge_array[:, :2]])
    np.savez_compressed(
        path, pairs=pair_index, counts=totals,
        mean_reward=np.asarray([model.rewards[pair] for pair in pairs]),
        successors=edge_array[:, :3], transition_count=edge_array[:, 3],
        transition_probability=edge_array[:, 3] / denominator,
        continuation_probability=edge_array[:, 4] / denominator,
        low=discretizer.low, high=discretizer.high, bins=discretizer.bins,
    )


def _format_interval(low: float, width: float, idx: int, bins: int, decimals: int) -> str:
    left = low + idx * width
    right = low + (idx + 1) * width
    left = 0.0 if abs(left) < 1e-12 else left
    right = 0.0 if abs(right) < 1e-12 else right
    bracket = "]" if idx == bins - 1 else ")"
    return f"[{left:.{decimals}f}, {right:.{decimals}f}{bracket}"


def export_discrete_state_table(npz_path: Path, csv_path: Path) -> int:
    """Export a human-readable discrete state index and empirical sample table from empirical_mdp.npz."""
    with np.load(npz_path, allow_pickle=False) as data:
        bins = int(data["bins"])
        low = tuple(float(v) for v in data["low"])
        high = tuple(float(v) for v in data["high"])
        pairs = data["pairs"]
        counts = data["counts"]
        mean_reward = data["mean_reward"]
        successors = data["successors"]
        t_prob = data["transition_probability"]
        c_prob = data["continuation_probability"]

    grid = CartPoleDiscretizer(bins, low, high)
    widths = [(hi - lo) / bins for lo, hi in zip(low, high, strict=True)]
    pair_info: dict[tuple[int, int], tuple[int, float]] = {
        (int(s), int(a)): (int(c), float(r))
        for (s, a), c, r in zip(pairs, counts, mean_reward, strict=True)
    }
    top_edge: dict[tuple[int, int], tuple[int, float, float]] = {}
    for (s, a, ns), p, pc in zip(successors, t_prob, c_prob, strict=True):
        key = (int(s), int(a))
        cand = (int(ns), float(p), float(pc))
        prev = top_edge.get(key)
        if prev is None or (cand[1], -cand[0]) > (prev[1], -prev[0]):
            top_edge[key] = cand

    observed_states = {int(s) for s in pairs[:, 0]}
    selected_states = sorted(observed_states | {0, grid.n_states - 1})

    fieldnames = [
        "state_id", "bin_x", "bin_xdot", "bin_theta", "bin_thetadot",
        "x_range", "xdot_range", "theta_range", "thetadot_range",
        "observed", "total_visits", "count_a0", "count_a1",
        "mean_reward_a0", "mean_reward_a1",
        "top_next_a0", "top_p_a0", "top_p_cont_a0",
        "top_next_a1", "top_p_a1", "top_p_cont_a1",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for state_id in selected_states:
        bx, bv, bt, bw = grid.decode(state_id)
        c0, r0 = pair_info.get((state_id, 0), (0, None))
        c1, r1 = pair_info.get((state_id, 1), (0, None))
        e0 = top_edge.get((state_id, 0))
        e1 = top_edge.get((state_id, 1))
        writer.writerow({
            "state_id": state_id,
            "bin_x": bx, "bin_xdot": bv, "bin_theta": bt, "bin_thetadot": bw,
            "x_range": _format_interval(low[0], widths[0], bx, bins, 2),
            "xdot_range": _format_interval(low[1], widths[1], bv, bins, 2),
            "theta_range": _format_interval(low[2], widths[2], bt, bins, 4),
            "thetadot_range": _format_interval(low[3], widths[3], bw, bins, 2),
            "observed": state_id in observed_states,
            "total_visits": c0 + c1,
            "count_a0": c0,
            "count_a1": c1,
            "mean_reward_a0": "" if r0 is None else f"{r0:.4f}",
            "mean_reward_a1": "" if r1 is None else f"{r1:.4f}",
            "top_next_a0": "" if e0 is None else e0[0],
            "top_p_a0": "" if e0 is None else f"{e0[1]:.4f}",
            "top_p_cont_a0": "" if e0 is None else f"{e0[2]:.4f}",
            "top_next_a1": "" if e1 is None else e1[0],
            "top_p_a1": "" if e1 is None else f"{e1[1]:.4f}",
            "top_p_cont_a1": "" if e1 is None else f"{e1[2]:.4f}",
        })
    write_text(csv_path, buf.getvalue())
    return len(selected_states)
