"""Lab 1 Phase 1: Inspect CartPole-v1 & MountainCar-v0 and run the 200-episode Random Agent baseline."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil
import sys

import gymnasium as gym
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from labs.lab1_rl_foundations.legacy.config import CSR_CONFIG_PATH, load_csr_config
from labs.lab1_rl_foundations.legacy.env_inspection import ENVIRONMENTS, inspect_environment
from src.utils.run_logger import RunLogger, write_json, write_text

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "docs" / "exp" / "random_baseline"


class RandomAgent:
    """Baseline agent that samples actions uniformly from the environment action space."""

    def __init__(self, action_space: gym.Space) -> None:
        self.action_space = action_space

    def select_action(self, obs: np.ndarray) -> int:
        del obs
        return int(self.action_space.sample())


def evaluate_random_agent(
    env_id: str = "CartPole-v1",
    num_episodes: int = 200,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Run RandomAgent for ``num_episodes`` seeded episodes and return (env_spec, episode_rows)."""
    if num_episodes < 1:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")

    rows: list[dict] = []
    with gym.make(env_id) as env:
        spec = inspect_environment(env, env_id)
        env.action_space.seed(seed)
        agent = RandomAgent(env.action_space)
        for ep in range(num_episodes):
            reset_seed = seed + ep
            obs, _ = env.reset(seed=reset_seed)
            total_reward = 0.0
            steps = 0
            while True:
                action = agent.select_action(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            rows.append(
                {
                    "episode": ep + 1,
                    "reset_seed": reset_seed,
                    "reward": total_reward,
                    "steps": steps,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
    return spec, rows


def summarize_rewards(rows: list[dict], env_id: str) -> dict:
    """Compute summary statistics and goal-attainment rate for a single environment."""
    rewards = np.array([row["reward"] for row in rows], dtype=np.float64)
    half = max(1, len(rewards) // 2)
    if env_id == "CartPole-v1":
        goal_reached = int(np.sum(rewards >= 500.0))
    else:
        goal_reached = int(np.sum([row["terminated"] for row in rows]))
    return {
        "episodes": int(rewards.size),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "median_reward": float(np.median(rewards)),
        "p10_reward": float(np.quantile(rewards, 0.1)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "first_half_mean": float(np.mean(rewards[:half])),
        "second_half_mean": float(np.mean(rewards[half:])) if half < rewards.size else None,
        "terminated_episodes": int(sum(row["terminated"] for row in rows)),
        "truncated_episodes": int(sum(row["truncated"] for row in rows)),
        "goal_reached_episodes": goal_reached,
        "goal_reached_pct": float(100.0 * goal_reached / rewards.size),
    }


def plot_learning_curve(
    env_id: str,
    seed: int,
    rewards: np.ndarray,
    output_path: Path,
    window: int = 20,
) -> Path:
    """Render and save episode return, moving average, and cumulative running mean curve."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(rewards) + 1)
    running_mean = np.cumsum(rewards) / episodes
    eff_window = min(window, len(rewards))
    kernel = np.ones(eff_window, dtype=np.float64) / eff_window
    ma = np.convolve(rewards, kernel, mode="valid")
    overall_mean = float(np.mean(rewards))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(episodes, rewards, alpha=0.35, color="#4C78A8", label="Episode reward")
    ax.plot(
        episodes[eff_window - 1 :],
        ma,
        color="#F58518",
        linewidth=2.0,
        label=f"Moving average ({eff_window} episodes)",
    )
    ax.plot(
        episodes,
        running_mean,
        color="#E45756",
        linewidth=2.0,
        label="Cumulative mean reward",
    )
    ax.axhline(
        overall_mean,
        color="#54A24B",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall mean ({overall_mean:.2f})",
    )
    ax.set_title(f"{env_id} — Random Agent Learning Curve ({len(rewards)} episodes, seed={seed})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CSR_CONFIG_PATH)
    parser.add_argument("--env", choices=(*ENVIRONMENTS, "both"), default="both")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    cfg = load_csr_config(args.config)
    p1 = cfg["phase1"]
    args.episodes = p1["episodes"] if args.episodes is None else args.episodes
    args.seed = cfg["seed"] if args.seed is None else args.seed
    args.window = p1["moving_average_window"] if args.window is None else args.window

    if args.episodes < 100:
        parser.error("Lab 1 Phase 1 requires at least 100 episodes.")
    if args.seed < 0 or args.window < 1:
        parser.error("seed must be nonnegative and window must be positive.")
    return args


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()

    environments = ENVIRONMENTS if args.env == "both" else (args.env,)
    name = f"phase1_random_{args.episodes}ep_seed{args.seed}"
    plot_paths = {env: f"plots/{env.lower()}_rewards.png" for env in environments}
    config_rel = f"metrics/{name}_config.json"
    history_rel = f"metrics/{name}_history.jsonl"
    summary_rel = "metrics/summary.json"
    metadata = {
        "what": "Uniform random episodic return, half-split trend, and termination breakdown",
        "why": "Establish the Lab 1 Phase 1 Random Agent baseline and verify lack of learning convergence",
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "where": "Gymnasium classic control on CPU",
        "who": "Lab 1 team, for course evaluation",
        "how": (
            f"{args.episodes} episodes per environment with base seed {args.seed} "
            f"(reset_seed = seed + ep_idx, action_space.seed(seed)), moving average window={args.window}."
        ),
    }
    runtime = {
        "python": platform.python_version(),
        "gymnasium": gym.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }

    output_root = args.output_root.resolve()
    with RunLogger(output_root, name) as run:
        directory = run.directory
        outputs = [config_rel, history_rel, summary_rel, *plot_paths.values(), f"logs/{name}.log"]
        write_json(
            directory / config_rel,
            {
                "config_file": args.config.name,
                "environments": list(environments),
                "episodes": args.episodes,
                "seed": args.seed,
                "window": args.window,
                "runtime": runtime,
                "5W1H": metadata,
                "outputs": outputs,
            },
        )
        specs: dict[str, dict] = {}
        results: dict[str, dict] = {}
        history: list[dict] = []
        for env_name in environments:
            spec, rows = evaluate_random_agent(env_name, num_episodes=args.episodes, seed=args.seed)
            specs[env_name] = spec
            stats = summarize_rewards(rows, env_name)
            results[env_name] = stats
            rewards_arr = np.array([row["reward"] for row in rows], dtype=np.float64)
            plot_learning_curve(env_name, args.seed, rewards_arr, directory / plot_paths[env_name], args.window)
            for row in rows:
                history.append({"environment": env_name, **row})
            run.info(
                "%s: mean=%.2f ± %.2f over %d episodes (min=%.0f, max=%.0f)",
                env_name,
                stats["mean_reward"],
                stats["std_reward"],
                stats["episodes"],
                stats["min_reward"],
                stats["max_reward"],
            )

        write_text(directory / history_rel, "".join(json.dumps(row) + "\n" for row in history))
        summary = {
            "5W1H": metadata,
            "runtime": runtime,
            "seed": args.seed,
            "episodes": args.episodes,
            "window": args.window,
            "environments": specs,
            "results": results,
        }
        write_json(directory / summary_rel, summary)

        if args.env == "both":
            (output_root / "results").mkdir(parents=True, exist_ok=True)
            (output_root / "plots").mkdir(parents=True, exist_ok=True)
            write_json(output_root / "results" / "phase1_summary.json", summary)
            for rel_plot in plot_paths.values():
                shutil.copyfile(directory / rel_plot, output_root / "plots" / Path(rel_plot).name)

        print(directory / summary_rel)


if __name__ == "__main__":
    main()
