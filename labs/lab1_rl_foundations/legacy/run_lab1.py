"""Run Lab 1 on CPU and save reproducible results and resumable checkpoints."""

import argparse
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import gymnasium as gym
import matplotlib
import numpy as np
import torch

from labs.lab1_rl_foundations.legacy.config import CONFIG_PATH, DEFAULT_ROOT, Settings, load_settings
from labs.lab1_rl_foundations.legacy.discretized_mdp import (
    CartPoleDiscretizer,
    EmpiricalMDP,
    collect_empirical_model,
    evaluate_model_fit,
)
from labs.lab1_rl_foundations.legacy.dynamic_programming import solve_pi, solve_vi
from labs.lab1_rl_foundations.legacy.env_inspection import ENVIRONMENTS, inspect
from labs.lab1_rl_foundations.legacy.random_agent import rollouts
from labs.lab1_rl_foundations.legacy.reporting import (
    plot_convergence,
    plot_returns,
    reward_stats,
    save_empirical_model,
)
from src.utils.run_logger import RunLogger, write_json, write_text

STAGES = ("model", "value_iteration", "policy_iteration", "evaluation")
PLOTS = ("cartpole_random", "mountaincar_random", "cartpole_comparison", "dp_convergence")


def now():
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def _revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _name(settings):
    return (f"lab1_seed{settings.seed}_bins{settings.bins_per_dimension}"
            f"_model{settings.model_collection_episodes}")


def _config(settings, name):
    return {
        "settings": asdict(settings),
        "seed_streams": {phase: settings.seed_for(phase) for phase in
                         ("sample", "validation", "cartpole", "mountaincar")},
        "runtime": {"python": platform.python_version(), "gymnasium": gym.__version__,
                    "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                    "torch": str(torch.__version__), "system": platform.system(),
                    "processor": platform.processor(), "device": "CPU"},
        "5W1H": {
            "what": "Random baselines, empirical CartPole MDP, VI and PI",
            "why": "Measure model quality and compare tabular planning with random control",
            "when": now(), "where": "Gymnasium classic control on CPU",
            "who": "Lab 1 team with Codex assistance, for course evaluation",
            "how": "Disjoint sample/validation/evaluation seeds; paired CartPole resets",
        },
        "outputs": [
            f"logs/{name}.log", f"metrics/{name}_config.json", f"metrics/{name}_history.jsonl",
            "metrics/summary.json", "metrics/empirical_mdp.npz", "metrics/dp_trace.json",
            f"checkpoints/{name}_last.pt", f"checkpoints/{name}_best.pt",
            *(f"plots/{key}.png" for key in PLOTS),
        ],
    }


def _save_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _checkpoint_path(directory, name, kind):
    return directory / "checkpoints" / f"{name}_{kind}.pt"


def _restore(root, name, resume, force_resume):
    if resume is None and not force_resume:
        return None, None
    if resume is True or resume is None:
        registry = json.loads((root / "runs" / "registry.json").read_text(encoding="utf-8"))
        if name not in registry:
            raise FileNotFoundError(f"No registered run for {name}")
        directory = root / "runs" / registry[name]
    else:
        directory = Path(resume)
    kind = "best" if force_resume else "last"
    state = torch.load(_checkpoint_path(directory, name, kind), map_location="cpu", weights_only=True)
    return directory, state


def _write_history(directory, name, state):
    records = [json.dumps({"kind": "stage", **stage}) for stage in state["stage_history"]]
    records.extend(json.dumps({"kind": "episode", "policy": policy, **row})
                   for policy, rows in state["history"].items() for row in rows)
    write_text(directory / "metrics" / f"{name}_history.jsonl", "\n".join(records) + "\n")


def _save_stage(logger, state, step):
    state["epoch"] = step
    state["global_step"] = state["model_state_dict"]["model"]["samples"] + sum(
        plan["backups"] for plan in state["model_state_dict"]["plans"].values()
    )
    state["timestamp"] = now()
    state["early_stop_triggered"] = step == len(STAGES)
    state["stage_history"].append({"epoch": step, "stage": STAGES[step - 1],
                                   "global_step": state["global_step"]})
    candidate = state["model_state_dict"]["plans"].get(STAGES[step - 1])
    if candidate is not None:
        best = state["best_val_loss"]
        if best is None or candidate["residual"] < best:
            state["best_val_loss"] = candidate["residual"]
            state["best_epoch"] = step
            _save_checkpoint(_checkpoint_path(logger.directory, logger.name, "best"), state)
    _save_checkpoint(_checkpoint_path(logger.directory, logger.name, "last"), state)
    _write_history(logger.directory, logger.name, state)
    logger.info("Saved checkpoint after %s", STAGES[step - 1])


def _plan(solver, model, settings):
    start = perf_counter()
    if solver == "value_iteration":
        result = solve_vi(model, settings.gamma, settings.tolerance, settings.max_vi_sweeps)
    else:
        result = solve_pi(model, settings.gamma, settings.tolerance, settings.max_pi_iterations,
                          settings.max_policy_evaluation_sweeps)
    return {
        "values": torch.from_numpy(result.values), "policy": torch.from_numpy(result.policy),
        "iterations": result.iterations, "evaluation_sweeps": result.evaluation_sweeps,
        "backups": int(result.backups), "residual": result.residual, "converged": result.converged,
        "wall_seconds": perf_counter() - start, "trace": result.trace,
    }


def _evaluate(settings, discretizer, plans):
    with gym.make("MountainCar-v0") as env:
        mountaincar = rollouts(env, settings.baseline_episodes, settings.seed_for("mountaincar"))
    with gym.make("CartPole-v1") as env:
        seed = settings.seed_for("cartpole")
        episodes = max(settings.baseline_episodes, settings.evaluation_episodes)
        random_scores = rollouts(env, episodes, seed)
        history = {"mountaincar_random": mountaincar, "cartpole_random": random_scores}
        for name, plan in plans.items():
            policy = plan["policy"].numpy()

            def select(observation, policy=policy):
                return int(policy[discretizer.encode(observation)])

            history[name] = rollouts(env, settings.evaluation_episodes, seed, select)
    return history


def _materialize(logger, settings, state, discretizer, model):
    directory = logger.directory
    metrics = directory / "metrics"
    plans = state["model_state_dict"]["plans"]
    history = state["history"]
    _write_history(directory, logger.name, state)
    save_empirical_model(metrics / "empirical_mdp.npz", discretizer, model)
    write_json(metrics / "dp_trace.json", {name: plan["trace"] for name, plan in plans.items()})
    plot_returns(history, settings.moving_average_window, directory / "plots")
    plot_convergence(plans, settings.tolerance, directory / "plots")

    strategies = {name: reward_stats(rows) for name, rows in history.items()}
    for name, plan in plans.items():
        strategies[name].update({metric: plan[metric] for metric in
                                 ("iterations", "evaluation_sweeps", "backups", "residual",
                                  "converged", "wall_seconds")})
    baseline = history["cartpole_random"]
    paired = baseline[:settings.evaluation_episodes]
    strategies["cartpole_random"] = reward_stats(baseline[:settings.baseline_episodes])
    active = sorted({state for state, _ in model.counts})
    vi = plans["value_iteration"]
    pi = plans["policy_iteration"]
    context = dict(state["config"]["5W1H"], when=now(), where=directory.name)
    summary = {
        "5W1H": context,
        "settings": asdict(settings),
        "runtime": state["config"]["runtime"],
        "environments": {name: inspect(name) for name in ENVIRONMENTS},
        "strategies": strategies,
        "paired_cartpole_random": reward_stats(paired),
        "paired_mean_gain": {
            name: float(np.mean([a["reward"] - b["reward"]
                                 for a, b in zip(history[name], paired, strict=True)]))
            for name in plans
        },
        "empirical_model": {
            "states": model.n_states, "transitions": model.samples,
            "observed_states": len(active), "observed_pairs": len(model.counts),
            "pair_coverage": len(model.counts) / (model.n_states * model.n_actions),
            "successor_edges": sum(map(len, model.transitions.values())),
            "discretization_low": list(settings.discretization_low),
            "discretization_high": list(settings.discretization_high),
            "build_seconds": state["build_seconds"],
            "dense_probability_bytes_float64": 8 * model.n_states**2 * model.n_actions,
            "sparse_artifact_bytes": (metrics / "empirical_mdp.npz").stat().st_size,
            "held_out_fit": state["model_fit"],
        },
        "dp_agreement": {
            "policy_on_observed_states": float(np.mean(
                vi["policy"][active].numpy() == pi["policy"][active].numpy(),
            )),
            "max_value_difference": float(torch.max(torch.abs(vi["values"] - pi["values"])).item()),
        },
        "outputs": state["config"]["outputs"],
    }
    write_json(metrics / "summary.json", summary)


def run_experiment(settings, output_root=DEFAULT_ROOT, resume=None, force_resume=False):
    name = _name(settings)
    output_root = output_root.resolve()
    directory, state = _restore(output_root, name, resume, force_resume)
    if state is not None and state["config"]["settings"] != asdict(settings):
        raise ValueError("Resume settings differ from the saved configuration")
    discretizer = CartPoleDiscretizer(
        settings.bins_per_dimension,
        settings.discretization_low,
        settings.discretization_high,
    )
    with RunLogger(output_root, name, directory) as logger:
        logger.info("Run %s", logger.directory.name)
        if state is None:
            config = _config(settings, name)
            state = {"epoch": 0, "model_state_dict": {"plans": {}}, "config": config,
                     "rng": config["seed_streams"], "commit": _revision(), "global_step": 0,
                     "best_val_loss": None, "best_epoch": None, "stage_history": [], "history": {}}
            write_json(logger.directory / "metrics" / f"{name}_config.json", config)
            start = perf_counter()
            with gym.make("CartPole-v1") as env:
                model = collect_empirical_model(
                    env, discretizer, settings.model_collection_episodes, settings.seed_for("sample"),
                )
                state["build_seconds"] = perf_counter() - start
                state["model_fit"] = evaluate_model_fit(
                    env, discretizer, model, settings.model_validation_episodes,
                    settings.seed_for("validation"),
                )
            state["model_state_dict"]["model"] = vars(model)
            _save_stage(logger, state, 1)
        else:
            model = EmpiricalMDP(**state["model_state_dict"]["model"])
            if state["early_stop_triggered"] and (logger.directory / "metrics" / "summary.json").is_file():
                logger.info("Run already completed")
                return logger.directory
        plans = state["model_state_dict"]["plans"]
        for step, solver in enumerate(STAGES[1:3], start=2):
            if state["epoch"] < step:
                plans[solver] = _plan(solver, model, settings)
                _save_stage(logger, state, step)
        if state["epoch"] < len(STAGES):
            state["history"] = _evaluate(settings, discretizer, plans)
            _save_stage(logger, state, len(STAGES))
        _materialize(logger, settings, state, discretizer, model)
        return logger.directory


def run(episodes=100, model_episodes=2_000, seed=42, bins=10, output_root=None):
    return run_experiment(
        Settings(seed=seed, baseline_episodes=episodes, evaluation_episodes=episodes,
                 model_collection_episodes=model_episodes, bins_per_dimension=bins),
        output_root or DEFAULT_ROOT,
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--model-episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    resume_options = parser.add_mutually_exclusive_group()
    resume_options.add_argument("--resume", nargs="?", const=True, type=Path)
    resume_options.add_argument("--force-resume", nargs="?", const=True, type=Path)
    args = parser.parse_args()
    try:
        settings = load_settings(args.config, seed=args.seed, baseline_episodes=args.episodes,
                                 evaluation_episodes=args.episodes, model_collection_episodes=args.model_episodes,
                                 bins_per_dimension=args.bins)
        directory = run_experiment(settings, args.output_root, args.resume or args.force_resume,
                                   force_resume=args.force_resume is not None)
    except (ValueError, FileNotFoundError, TypeError) as error:
        parser.error(str(error))
    print(directory)


if __name__ == "__main__":
    main()
