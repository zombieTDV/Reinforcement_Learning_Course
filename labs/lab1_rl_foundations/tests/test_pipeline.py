"""Fast I/O, lifecycle and Gymnasium contract checks for Lab 1."""

import csv
import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from labs.lab1_rl_foundations.legacy import run_lab1
from labs.lab1_rl_foundations.legacy.config import CONFIG_PATH, Settings, load_settings
from labs.lab1_rl_foundations.legacy.discretized_mdp import CartPoleDiscretizer, collect_empirical_model
from labs.lab1_rl_foundations.legacy.env_inspection import inspect
from labs.lab1_rl_foundations.legacy.random_agent import rollouts
from labs.lab1_rl_foundations.legacy.reporting import export_discrete_state_table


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
    table_csv = tmp_path / "discrete_state_space_table.csv"
    row_count = export_discrete_state_table(resumed / "metrics" / "empirical_mdp.npz", table_csv)
    table_rows = list(csv.DictReader(table_csv.open(encoding="utf-8")))
    assert row_count == len(table_rows)
    assert table_rows[0]["state_id"] == "0"
    assert table_rows[-1]["state_id"] == str(settings.bins_per_dimension**4 - 1)
    assert sum(int(r["total_visits"]) for r in table_rows) == finished["model_state_dict"]["model"]["samples"]
    best = next((directory / "checkpoints").glob("*_best.pt"))
    assert torch.load(best, weights_only=True)["best_epoch"] in (2, 3)


def test_unified_config_has_disjoint_seed_streams_and_matches_phase1_phase3(tmp_path):
    settings = load_settings(CONFIG_PATH)
    assert settings.seeds == (42, 10_042, 20_042)
    assert settings.discretization_low == (-4.8, -4.0, -0.41888, -4.0)
    assert settings.discretization_high == (4.8, 4.0, 0.41888, 4.0)

    # All reset seeds across all 3 seeds and all 4 phases must be strictly disjoint.
    max_budget = max(settings.budget_sweep)
    phase_counts = {
        "sample": max_budget,
        "validation": settings.model_validation_episodes,
        "cartpole": max(settings.baseline_episodes, settings.evaluation_episodes),
        "mountaincar": settings.baseline_episodes,
    }
    seen: set[int] = set()
    for phase, count in phase_counts.items():
        for seed in settings.seeds:
            stream = settings.seed_for(phase, base_seed=seed)
            block = set(range(stream, stream + count))
            assert seen.isdisjoint(block), f"overlapping reset seeds in {phase} for seed {seed}"
            seen.update(block)

    # Phase 1 stream seed matches Phase 3 baseline rollouts bit-for-bit.
    smoke = Settings(seed=42, baseline_episodes=3, evaluation_episodes=3,
                     model_collection_episodes=5, model_validation_episodes=2, bins_per_dimension=4)
    run_dir = run_lab1.run_experiment(smoke, tmp_path)
    summary = json.loads((run_dir / "metrics" / "summary.json").read_text(encoding="utf-8"))
    with gym.make("CartPole-v1") as env:
        phase1_rows = rollouts(env, 3, smoke.seed_for_env("CartPole-v1"))
    assert np.mean([r["reward"] for r in phase1_rows]) == pytest.approx(
        summary["strategies"]["cartpole_random"]["mean_reward"],
    )
