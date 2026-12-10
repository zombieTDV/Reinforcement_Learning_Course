"""Fast I/O, lifecycle and Gymnasium contract checks for Lab 1."""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from labs.lab1_rl_foundations.src import run_lab1
from labs.lab1_rl_foundations.src.config import Settings
from labs.lab1_rl_foundations.src.discretized_mdp import CartPoleDiscretizer, collect_empirical_model
from labs.lab1_rl_foundations.src.env_inspection import inspect


@pytest.mark.parametrize(("env_id", "dimensions", "step_limit"), [
    ("CartPole-v1", 4, 500), ("MountainCar-v0", 2, 200),
])
def test_environment_inspection(env_id, dimensions, step_limit):
    result = inspect(env_id)
    assert result["observation_dimensions"] == dimensions
    assert str(step_limit) in result["truncated"]
    assert result["action_type"] == "discrete"


def test_time_limit_retains_transition_probability_and_continuation():
    discretizer = CartPoleDiscretizer(10)
    with gym.make("CartPole-v1", max_episode_steps=1) as env:
        model = collect_empirical_model(env, discretizer, 3, 22)
    assert model.samples == 3
    assert model.continuation_counts == model.transitions
    for state, action in model.counts:
        assert sum(model.transition_probabilities(state, action).values()) == pytest.approx(1)
    assert discretizer.decode(9_999) == (9, 9, 9, 9)


def test_interrupted_run_resumes_with_original_model_and_paired_seeds(tmp_path, monkeypatch):
    settings = Settings(baseline_episodes=2, model_collection_episodes=8,
                        evaluation_episodes=2, model_validation_episodes=3, bins_per_dimension=4)
    solve = run_lab1._plan

    def interrupt(solver, model, settings):
        if solver == "policy_iteration":
            raise RuntimeError("interrupted before policy iteration")
        return solve(solver, model, settings)

    with monkeypatch.context() as patch:
        patch.setattr(run_lab1, "_plan", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            run_lab1.run_experiment(settings, tmp_path)
    directory = next(path for path in (tmp_path / "runs").iterdir() if path.is_dir())
    last = next((directory / "checkpoints").glob("*_last.pt"))
    before = torch.load(last, weights_only=True)
    assert before["epoch"] == 2

    resumed = run_lab1.run_experiment(settings, tmp_path, resume=True)
    assert resumed == directory
    finished = torch.load(last, weights_only=True)
    assert finished["epoch"] == 4
    assert before["model_state_dict"]["model"] == finished["model_state_dict"]["model"]
    history = finished["history"]
    seeds = [row["reset_seed"] for row in history["cartpole_random"]]
    assert seeds == [row["reset_seed"] for row in history["value_iteration"]]
    assert seeds == [row["reset_seed"] for row in history["policy_iteration"]]
    assert len(history["mountaincar_random"]) == 2
    summary = json.loads((resumed / "metrics" / "summary.json").read_text())
    assert all((resumed / output).is_file() for output in summary["outputs"])
    with np.load(resumed / "metrics" / "empirical_mdp.npz", allow_pickle=False) as data:
        assert data["counts"].sum() == finished["model_state_dict"]["model"]["samples"]
    best = next((directory / "checkpoints").glob("*_best.pt"))
    assert torch.load(best, weights_only=True)["best_epoch"] in (2, 3)
