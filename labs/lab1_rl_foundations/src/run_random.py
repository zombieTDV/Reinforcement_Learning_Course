"""Inspect and evaluate the uniform random policy in one Gymnasium environment."""

import argparse
import json
from pathlib import Path

import gymnasium as gym

from labs.lab1_rl_foundations.src.config import LAB_ROOT
from labs.lab1_rl_foundations.src.env_inspection import ENVIRONMENTS, inspect_environment
from labs.lab1_rl_foundations.src.random_agent import rollouts
from labs.lab1_rl_foundations.src.reporting import plot_baseline, reward_stats
from labs.lab1_rl_foundations.src.run_lab1 import now
from src.utils.run_logger import RunLogger, write_json, write_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ENVIRONMENTS, default=ENVIRONMENTS[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=LAB_ROOT / "experiments" / "random_baseline")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")
    name = f"{args.env.lower()}_random_seed{args.seed}"
    metadata = {
        "what": "Uniform random episodic return and end conditions",
        "why": "Provide a no-learning baseline",
        "when": now(), "where": "Gymnasium classic control on CPU",
        "who": "Lab 1 team with Codex assistance, for course evaluation",
        "how": f"{args.episodes} episodes; seed {args.seed}; moving average window <= 10",
    }
    with gym.make(args.env) as env, RunLogger(args.output_root, name) as run:
        spec = inspect_environment(env, args.env)
        print(json.dumps(spec, indent=2))
        directory = run.directory
        outputs = [f"metrics/{name}_history.jsonl", "metrics/summary.json", "plots/rewards.png",
                   f"logs/{name}.log"]
        write_json(directory / "metrics" / f"{name}_config.json", {
            "environment": args.env, "episodes": args.episodes, "seed": args.seed,
            "5W1H": metadata, "outputs": outputs,
        })
        rows = rollouts(env, args.episodes, args.seed)
        write_text(directory / outputs[0], "".join(json.dumps(row) + "\n" for row in rows))
        stats = reward_stats(rows)
        plot_baseline(rows, 10, args.env, directory / outputs[2])
        write_json(directory / outputs[1], {"5W1H": metadata, "environment": spec, "results": stats})
        run.info("%s: mean return %.2f over %d episodes (%s)", args.env, stats["mean_reward"],
                 args.episodes, directory.name)


if __name__ == "__main__":
    main()
