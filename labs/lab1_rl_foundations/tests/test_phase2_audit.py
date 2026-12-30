"""Unit and artifact-integrity tests for Lab 1 Phase 1 baseline and Phase 2 Model-Based MDP audit."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from scipy import sparse

from labs.lab1_rl_foundations.legacy.audit_plots import (
    plot_coverage_vs_lambda,
    plot_model_vs_real_distribution,
)
from labs.lab1_rl_foundations.legacy.model_audit import (
    CARTPOLE_AUDIT_BOUNDS,
    RawTransitionDataset,
    StateDiscretizer,
    build_empirical_model_audit,
    compare_length_distributions,
    generate_raw_cartpole_dataset,
    load_raw_dataset,
    save_nb_audit_artifacts,
    save_raw_dataset,
    simulate_random_episodes_in_model,
    step_cartpole_batch,
    validate_raw_dataset,
)
from labs.lab1_rl_foundations.legacy.phase1_random_baseline import (
    evaluate_random_agent,
    plot_learning_curve,
    summarize_rewards,
)

LAB_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_state_discretizer_mixed_radix_and_terminal_state() -> None:
    disc = StateDiscretizer(bins=10, bounds=CARTPOLE_AUDIT_BOUNDS)
    assert disc.n_states == 10_000
    assert disc.terminal_state == 10_000
    assert disc.total_states == 10_001

    samples = np.array(
        [
            [-10.0, -10.0, -1.0, -10.0],
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 1.0, 10.0],
        ],
        dtype=np.float64,
    )
    ids = disc.encode_batch(samples)
    assert ids.tolist() == [0, 5555, 9999]
    for obs, sid in zip(samples, ids, strict=True):
        assert disc.encode(obs) == int(sid)
        assert disc.decode(int(sid)) == disc.encode_tuple(obs)
    assert disc.decode(disc.terminal_state) == (-1, -1, -1, -1)


def test_step_cartpole_batch_matches_gymnasium_cartpole() -> None:
    rng = np.random.default_rng(123)
    lows = np.array([lo for lo, _ in CARTPOLE_AUDIT_BOUNDS], dtype=np.float64)
    highs = np.array([hi for _, hi in CARTPOLE_AUDIT_BOUNDS], dtype=np.float64)
    states = rng.uniform(lows * 0.9, highs * 0.9, size=(12, 4))
    actions = rng.integers(0, 2, size=12, dtype=np.int64)

    next_batch, rewards_batch, term_batch = step_cartpole_batch(states, actions)

    with gym.make("CartPole-v1") as env:
        env.reset(seed=0)
        for i in range(states.shape[0]):
            env.unwrapped.state = tuple(float(v) for v in states[i])
            env.unwrapped.steps_beyond_terminated = None
            obs, reward, terminated, _, _ = env.step(int(actions[i]))
            np.testing.assert_allclose(next_batch[i], obs, atol=1e-6)
            assert rewards_batch[i] == pytest.approx(float(reward))
            assert bool(term_batch[i]) == bool(terminated)


def test_generate_validate_save_load_and_sha256_tamper_detection(tmp_path: Path) -> None:
    uniform_ds = generate_raw_cartpole_dataset(n_samples=200, sampling="uniform", seed=42)
    stats = validate_raw_dataset(uniform_ds, sampling="uniform")
    assert stats["n_samples"] == 200
    assert all(v == 0.0 for v in stats["out_of_bounds_pct"].values())

    rollout_ds = generate_raw_cartpole_dataset(n_samples=80, sampling="rollout", seed=7)
    r_stats = validate_raw_dataset(rollout_ds, sampling="rollout")
    assert r_stats["n_samples"] == 80
    assert r_stats["out_of_bounds_pct"]["x"] == 0.0
    assert r_stats["out_of_bounds_pct"]["theta"] == 0.0

    # Sanity guards must reject invalid rewards, NaNs, and out-of-bounds uniform states
    bad_reward = RawTransitionDataset(
        s=uniform_ds.s.copy(),
        a=uniform_ds.a.copy(),
        r=np.zeros_like(uniform_ds.r),
        s2=uniform_ds.s2.copy(),
        terminated=uniform_ds.terminated.copy(),
    )
    with pytest.raises(ValueError, match="rewards == 1.0"):
        validate_raw_dataset(bad_reward, sampling="uniform")

    bad_nan_s = uniform_ds.s.copy()
    bad_nan_s[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_raw_dataset(
            RawTransitionDataset(bad_nan_s, uniform_ds.a, uniform_ds.r, uniform_ds.s2, uniform_ds.terminated),
            sampling="uniform",
        )

    bad_oob_s = uniform_ds.s.copy()
    bad_oob_s[0, 0] = 5.0
    with pytest.raises(ValueError, match="out of bounds"):
        validate_raw_dataset(
            RawTransitionDataset(bad_oob_s, uniform_ds.a, uniform_ds.r, uniform_ds.s2, uniform_ds.terminated),
            sampling="uniform",
        )

    # Save + load + SHA-256 tamper check
    npz_path = tmp_path / "raw" / "sample.npz"
    meta_dir = tmp_path / "meta"
    saved = save_raw_dataset(uniform_ds, npz_path=npz_path, sampling="uniform", seed=42, meta_dir=meta_dir)
    assert saved.npz_path.is_file()
    assert saved.meta_path.is_file()
    assert saved.sha256_path.is_file()

    loaded_ds, loaded_meta = load_raw_dataset(npz_path, verify_sha256=True, meta_dir=meta_dir)
    assert loaded_ds.n_samples == 200
    assert loaded_meta["sha256"] == saved.metadata["sha256"]
    np.testing.assert_array_equal(loaded_ds.a, uniform_ds.a)

    # Tamper .npz bytes and verify SHA-256 mismatch error
    npz_path.write_bytes(npz_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_raw_dataset(npz_path, verify_sha256=True, meta_dir=meta_dir)


def test_empirical_model_audit_coverage_and_se_diagnostics() -> None:
    ds = generate_raw_cartpole_dataset(n_samples=6_000, sampling="uniform", seed=42)

    # Dense grid: NB=2 -> 16 states -> 32 (s, a) pairs -> lambda=187.5 -> 100% coverage
    disc_dense = StateDiscretizer(bins=2, bounds=CARTPOLE_AUDIT_BOUNDS)
    audit_dense = build_empirical_model_audit(disc_dense, ds)
    assert audit_dense.lam == pytest.approx(6_000 / 32.0)
    assert audit_dense.coverage_pct == pytest.approx(100.0)
    assert audit_dense.coverage_theory_pct == pytest.approx(100.0 * (1.0 - math.exp(-audit_dense.lam)))
    assert audit_dense.n_min > 0
    assert audit_dense.se_worst == pytest.approx(0.5 / math.sqrt(audit_dense.n_min))
    assert audit_dense.r_hat_min == pytest.approx(1.0)
    assert audit_dense.r_hat_mean == pytest.approx(1.0)
    assert audit_dense.r_hat_max == pytest.approx(1.0)
    for act in range(2):
        row_sums = np.asarray(audit_dense.P[act].sum(axis=1)).ravel()[: disc_dense.n_states]
        np.testing.assert_allclose(row_sums, np.ones(disc_dense.n_states), atol=1e-12)

    # Sparse grid: NB=10 -> 20,000 (s, a) pairs with only 1,000 samples -> n_min=0, se_worst=None
    disc_sparse = StateDiscretizer(bins=10, bounds=CARTPOLE_AUDIT_BOUNDS)
    audit_sparse = build_empirical_model_audit(disc_sparse, ds, n_samples=1_000)
    assert audit_sparse.n_min == 0
    assert audit_sparse.se_worst is None
    assert 0.0 < audit_sparse.coverage_pct < 20.0


def test_model_rollout_matches_analytical_geometric_and_handles_unseen() -> None:
    disc = StateDiscretizer(bins=2, bounds=CARTPOLE_AUDIT_BOUNDS)
    term_id = disc.terminal_state
    total = disc.total_states

    # Synthetic MDP where state 0 stays at 0 with p=0.9 and goes to TERM with p=0.1 -> E[L] = 10.0
    p_mat = sparse.lil_matrix((total, total), dtype=np.float64)
    p_mat[0, 0] = 0.9
    p_mat[0, term_id] = 0.1
    p_csr = p_mat.tocsr()

    init_states = np.zeros(4_000, dtype=np.int64)
    res = simulate_random_episodes_in_model(
        discretizer=disc,
        P=(p_csr, p_csr),
        num_episodes=4_000,
        max_steps=500,
        seed=42,
        init_states_discrete=init_states,
    )
    assert res.unseen_stops == 0
    assert res.term_stops == 4_000
    assert abs(float(np.mean(res.lengths)) - 10.0) < 0.6

    # Empty transition matrix -> every episode stops on step 1 as unseen
    empty_p = sparse.csr_matrix((total, total), dtype=np.float64)
    unseen_res = simulate_random_episodes_in_model(
        discretizer=disc,
        P=(empty_p, empty_p),
        num_episodes=50,
        max_steps=500,
        seed=7,
        init_states_discrete=np.zeros(50, dtype=np.int64),
    )
    assert unseen_res.unseen_stops == 50
    assert unseen_res.unseen_stop_pct == pytest.approx(100.0)
    np.testing.assert_array_equal(unseen_res.lengths, np.ones(50, dtype=np.float64))


def test_save_nb_artifacts_and_headless_plots(tmp_path: Path) -> None:
    ds = generate_raw_cartpole_dataset(n_samples=1_000, sampling="uniform", seed=42)
    disc = StateDiscretizer(bins=4, bounds=CARTPOLE_AUDIT_BOUNDS)
    audit = build_empirical_model_audit(disc, ds)
    saved = save_nb_audit_artifacts(audit, {"nb": 4, "lam": audit.lam}, tmp_path / "nb_4")
    for key in ("counts_a0", "counts_a1", "n_sa", "metrics"):
        assert saved[key].is_file()

    grid_rows = [
        {
            "nb": 4,
            "lam": audit.lam,
            "coverage_pct": audit.coverage_pct,
            "coverage_ge10_pct": audit.coverage_ge10_pct,
        }
    ]
    q1_path = plot_coverage_vs_lambda(grid_rows, tmp_path / "q1.png")
    assert q1_path.read_bytes().startswith(PNG_MAGIC)

    real_lengths = np.array([15.0, 20.0, 25.0, 30.0], dtype=np.float64)
    model_lengths = np.array([12.0, 14.0, 18.0, 20.0], dtype=np.float64)
    comp = compare_length_distributions(real_lengths, model_lengths)
    q2_path = plot_model_vs_real_distribution(
        real_lengths=real_lengths,
        model_results_by_nb={
            4: {
                "lengths": model_lengths,
                "lam": audit.lam,
                "model_mean": comp["model_mean"],
                "model_std": comp["model_std"],
                "wasserstein_dist": comp["wasserstein_dist"],
                "ks_stat": comp["ks_stat"],
                "unseen_stop_pct": 0.0,
            }
        },
        output_path=tmp_path / "q2.png",
    )
    assert q2_path.read_bytes().startswith(PNG_MAGIC)


def test_phase1_random_baseline_smoke_and_summary(tmp_path: Path) -> None:
    spec_cp, rows_cp = evaluate_random_agent("CartPole-v1", num_episodes=20, seed=42)
    assert spec_cp["observation_dimensions"] == 4
    summary_cp = summarize_rewards(rows_cp, "CartPole-v1")
    assert summary_cp["episodes"] == 20
    assert summary_cp["min_reward"] >= 8.0

    spec_mc, rows_mc = evaluate_random_agent("MountainCar-v0", num_episodes=5, seed=42)
    assert spec_mc["observation_dimensions"] == 2
    summary_mc = summarize_rewards(rows_mc, "MountainCar-v0")
    assert summary_mc["mean_reward"] == pytest.approx(-200.0)
    assert summary_mc["goal_reached_episodes"] == 0

    plot_path = plot_learning_curve(
        "CartPole-v1",
        seed=42,
        rewards=np.array([r["reward"] for r in rows_cp], dtype=np.float64),
        output_path=tmp_path / "cp.png",
        window=5,
    )
    assert plot_path.read_bytes().startswith(PNG_MAGIC)


def test_phase1_and_phase2_published_artifacts_integrity() -> None:
    # Phase 1 published artifacts
    p1_root = LAB_ROOT / "docs" / "exp" / "random_baseline"
    p1_summary_path = p1_root / "results" / "phase1_summary.json"
    assert p1_summary_path.is_file()
    p1_summary = json.loads(p1_summary_path.read_text(encoding="utf-8"))
    assert p1_summary["episodes"] == 200
    assert p1_summary["seed"] == 42
    assert p1_summary["results"]["CartPole-v1"]["mean_reward"] == pytest.approx(23.765)
    assert p1_summary["results"]["MountainCar-v0"]["mean_reward"] == pytest.approx(-200.0)
    for plot_name in ("cartpole-v1_rewards.png", "mountaincar-v0_rewards.png"):
        assert (p1_root / "plots" / plot_name).read_bytes().startswith(PNG_MAGIC)

    # Phase 2 published artifacts
    p2_root = LAB_ROOT / "docs" / "exp" / "phase2_model_audit"
    summary_csv = p2_root / "results" / "summary.csv"
    grid_csv = p2_root / "results" / "coverage_grid.csv"
    meta_json = p2_root / "results" / "cartpole_500k.meta.json"
    sha_file = p2_root / "results" / "cartpole_500k.sha256"
    for path in (summary_csv, grid_csv, meta_json, sha_file):
        assert path.is_file(), f"Missing Phase 2 artifact: {path}"

    summary_rows = list(csv.DictReader(summary_csv.open(encoding="utf-8")))
    grid_rows = list(csv.DictReader(grid_csv.open(encoding="utf-8")))
    assert [int(r["nb"]) for r in summary_rows] == [4, 6, 8, 10, 14, 18]
    assert len(grid_rows) == 30

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["n_samples"] == 500_000
    assert meta["sampling"] == "uniform"
    assert meta["seed"] == 42
    assert sha_file.read_text(encoding="utf-8").strip().startswith(meta["sha256"])

    for nb in (4, 6, 8, 10, 14, 18):
        metrics_path = p2_root / "results" / f"nb_{nb}" / "metrics.json"
        assert metrics_path.is_file()
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert m["discretization"]["nb"] == nb
        assert m["q1_coverage"]["r_hat_mean"] == pytest.approx(1.0)

    for plot_name in ("q1_coverage_vs_lambda.png", "q2_model_vs_real_dist.png"):
        assert (p2_root / "plots" / plot_name).read_bytes().startswith(PNG_MAGIC)
