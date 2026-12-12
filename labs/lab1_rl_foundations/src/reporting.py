"""Reward summaries, plots and compact machine-readable run artifacts."""

from pathlib import Path

import matplotlib
import numpy as np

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
