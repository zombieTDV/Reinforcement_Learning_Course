"""Inspect Gymnasium environments and run the random baseline for Lab 1 Phase 1."""

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import gymnasium as gym

from labs.lab1_rl_foundations.src.env_inspection import ENVIRONMENTS, inspect_environment
from labs.lab1_rl_foundations.src.random_agent import rollouts
from labs.lab1_rl_foundations.src.reporting import plot_baseline, reward_stats
from src.utils.run_logger import RunLogger, write_json, write_text

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "random_baseline"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=(*ENVIRONMENTS, "both"), default=ENVIRONMENTS[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")

    both = args.env == "both"
    environments = ENVIRONMENTS if both else (args.env,)
    prefix = "phase1" if both else args.env.lower()
    name = f"{prefix}_random_seed{args.seed}"
    plot_paths = {
        env: f"plots/{env.lower()}_rewards.png" if both else "plots/rewards.png"
        for env in environments
    }
    config_path = f"metrics/{name}_config.json"
    history_path = f"metrics/{name}_history.jsonl"
    summary_path = "metrics/summary.json"
    metadata = {
        "what": "Uniform random episodic return and end conditions",
        "why": "Measure the baseline and compare both halves of the run",
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "where": "Gymnasium classic control on CPU",
        "who": "Lab 1 team with Codex assistance, for course evaluation",
        "how": (f"{args.episodes} episodes per environment; reset seed {args.seed} + episode index "
                f"(zero based); action RNG seed {args.seed}; moving average window <= 10"),
    }
    runtime = {"python": platform.python_version(), "gymnasium": gym.__version__}
    with RunLogger(args.output_root, name) as run:
        directory = run.directory
        outputs = [config_path, history_path, summary_path, *plot_paths.values(), f"logs/{name}.log"]
        write_json(directory / config_path, {
            "environment": args.env, "episodes": args.episodes, "seed": args.seed,
            "environments": environments, "runtime": runtime, "5W1H": metadata, "outputs": outputs,
        })
        specs, results = {}, {}
        history = []
        for env_name in environments:
            with gym.make(env_name) as env:
                spec = inspect_environment(env, env_name)
                specs[env_name] = spec
                print(json.dumps(spec, indent=2), flush=True)
                rows = rollouts(env, args.episodes, args.seed)
            history.extend({"environment": env_name, **row} if both else row for row in rows)
            stats = reward_stats(rows)
            results[env_name] = stats
            plot_baseline(rows, 10, env_name, directory / plot_paths[env_name])
            run.info("%s: mean return %.2f over %d episodes", env_name, stats["mean_reward"],
                     args.episodes)

        write_text(directory / history_path, "".join(json.dumps(row) + "\n" for row in history))
        summary = {"5W1H": metadata, "runtime": runtime}
        if both:
            summary.update(environments=specs, results=results)
        else:
            summary.update(environment=specs[args.env], results=results[args.env])
        write_json(directory / summary_path, summary)
        print(directory / summary_path)


if __name__ == "__main__":
    main()
