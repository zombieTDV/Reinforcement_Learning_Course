"""Inspect Gymnasium environments and run the random baseline for Lab 1 Phase 1."""

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from statistics import fmean

import gymnasium as gym
import matplotlib
import numpy as np

from labs.lab1_rl_foundations.src.env_inspection import ENVIRONMENTS, inspect_environment
from labs.lab1_rl_foundations.src.random_agent import rollouts
from labs.lab1_rl_foundations.src.reporting import plot_baseline, reward_stats
from src.utils.run_logger import RunLogger, write_json, write_text

DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "experiments" / "random_baseline"


def _summarize_env(rows_by_seed):
    seed_stats = {seed: reward_stats(rows) for seed, rows in rows_by_seed.items()}
    pooled = reward_stats([row for rows in rows_by_seed.values() for row in rows])
    # Split each run first, so consecutive seeds never stand in for early and late episodes.
    for key in ("first_half_mean", "second_half_mean"):
        means = [stats[key] for stats in seed_stats.values() if stats[key] is not None]
        pooled[key] = fmean(means) if means else None
    return pooled, seed_stats


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=(*ENVIRONMENTS, "both"), default=ENVIRONMENTS[0])
    parser.add_argument("--episodes", type=int, default=100)
    seed_args = parser.add_mutually_exclusive_group()
    seed_args.add_argument("--seed", type=int, default=42)
    seed_args.add_argument("--seeds", type=int, nargs="+",
                           help="Repeat the rollout for each base seed.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if args.episodes < 1 or min(seeds) < 0:
        parser.error("episodes must be positive and seeds must be nonnegative")
    if len(set(seeds)) != len(seeds):
        parser.error("seeds must be distinct")

    both = args.env == "both"
    multi_seed = len(seeds) > 1
    environments = ENVIRONMENTS if both else (args.env,)
    prefix = "phase1" if both else args.env.lower()
    name = f"{prefix}_random_multiseed" if multi_seed else f"{prefix}_random_seed{seeds[0]}"
    plot_paths = {
        env: f"plots/{env.lower()}_rewards.png" if both else "plots/rewards.png"
        for env in environments
    }
    config_path = f"metrics/{name}_config.json"
    history_path = f"metrics/{name}_history.jsonl"
    summary_path = "metrics/summary.json"
    trace_path = "metrics/first_episode_trace.json"
    metadata = {
        "what": "Uniform random episodic return and end conditions",
        "why": "Measure the baseline and compare both halves of the run",
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "where": "Gymnasium classic control on CPU",
        "who": "Lab 1 team with Codex assistance, for course evaluation",
        "how": (f"{args.episodes} episodes per environment and base seed {seeds}. "
                "Reset seed = base seed + zero-based episode index. Action RNG uses the base seed. "
                "Plot averages the return at each episode index across seeds and smooths over up to 10 episodes."),
    }
    runtime = {
        "python": platform.python_version(), "gymnasium": gym.__version__,
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
    }
    with RunLogger(args.output_root, name) as run:
        directory = run.directory
        outputs = [config_path, history_path, summary_path, trace_path, *plot_paths.values(),
                   f"logs/{name}.log"]
        write_json(directory / config_path, {
            "environment": args.env, "episodes": args.episodes, "seed": seeds[0], "seeds": seeds,
            "environments": environments, "runtime": runtime, "5W1H": metadata, "outputs": outputs,
        })
        specs, results, results_by_seed, examples = {}, {}, {}, {}
        history = []
        for env_name in environments:
            first_trace = []
            rows_by_seed = {}
            with gym.make(env_name) as env:
                spec = inspect_environment(env, env_name)
                specs[env_name] = spec
                print(json.dumps(spec, indent=2), flush=True)
                for seed in seeds:
                    rows = rollouts(env, args.episodes, seed,
                                    first_episode_trace=first_trace if seed == seeds[0] else None)
                    rows_by_seed[seed] = rows
                    for row in rows:
                        tagged = {"environment": env_name, **row} if both else dict(row)
                        if multi_seed:
                            tagged["seed"] = seed
                        history.append(tagged)
            first_episode = rows_by_seed[seeds[0]][0]
            examples[env_name] = {"episode": first_episode, "transitions": first_trace}
            stats, seed_stats = _summarize_env(rows_by_seed)
            results[env_name] = stats
            results_by_seed[env_name] = seed_stats
            episode_means = [
                {"reward": fmean(row["reward"] for row in episode_rows)}
                for episode_rows in zip(*rows_by_seed.values(), strict=True)
            ]
            plot_baseline(episode_means, 10, env_name, directory / plot_paths[env_name],
                          seed_count=len(seeds))
            run.info("%s: mean return %.2f over %d episodes", env_name, stats["mean_reward"],
                     stats["episodes"])

        write_text(directory / history_path, "".join(json.dumps(row) + "\n" for row in history))
        write_json(directory / trace_path, examples)
        summary = {"5W1H": metadata, "runtime": runtime, "seeds": seeds}
        if multi_seed:
            summary["results_by_seed"] = results_by_seed
        if both:
            summary.update(environments=specs, results=results)
        else:
            summary.update(environment=specs[args.env], results=results[args.env])
        write_json(directory / summary_path, summary)
        print(directory / summary_path)


if __name__ == "__main__":
    main()
