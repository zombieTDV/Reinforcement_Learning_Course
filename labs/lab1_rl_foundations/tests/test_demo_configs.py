"""Headless unit tests for Lab 1 configurable HUD demos (default, relaxed, no_truncate)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from labs.lab1_rl_foundations.legacy.demo import (
    basic_gym_pipeline,
    demo_cartpole_dp_inference as dp_demo,
    demo_cartpole_hud_config_terminate as cp_demo,
    demo_mountain_car_hud_config_terminate as mc_demo,
)


def test_basic_gym_pipeline_runs_headless(capsys):
    basic_gym_pipeline.main(env_id="CartPole-v1", render_mode=None)
    captured = capsys.readouterr().out
    assert "Observation space:" in captured
    assert "Kết thúc sau" in captured


def test_cartpole_demo_presets_and_overrides():
    all_cfgs = cp_demo.resolve_configs("all")
    assert [c.mode for c in all_cfgs] == ["default", "relaxed", "no_truncate"]
    assert all_cfgs[0].theta_deg == 12.0 and all_cfgs[0].max_steps == 500
    assert all_cfgs[1].theta_deg == 90.0 and all_cfgs[1].max_steps == 1000
    assert all_cfgs[2].max_steps is None

    custom = cp_demo.resolve_configs("default", theta_deg=45.0, max_steps=100)[0]
    assert custom.theta_deg == 45.0
    assert custom.max_steps == 100

    no_trunc = cp_demo.resolve_configs("relaxed", disable_truncate=True)[0]
    assert no_trunc.max_steps is None


def test_cartpole_build_env_applies_thresholds_and_no_truncate():
    cfg = cp_demo.resolve_configs("relaxed")[0]
    env = cp_demo.build_env(cfg, render_mode=None)
    try:
        assert math.isclose(env.unwrapped.theta_threshold_radians, math.radians(90.0))
        assert math.isclose(env.unwrapped.x_threshold, 3.6)
        assert env.spec.max_episode_steps == 1000
    finally:
        env.close()

    # No-truncate mode must remove TimeLimit wrapper completely
    nt_cfg = cp_demo.resolve_configs("no_truncate")[0]
    nt_env = cp_demo.build_env(nt_cfg, render_mode=None)
    try:
        assert nt_env.spec.max_episode_steps is None
        obs, _ = nt_env.reset(seed=42)
        _, _, _, truncated, _ = nt_env.step(1)
        assert truncated is False
        reason, _ = cp_demo.get_end_reason([0.0, 0.0, math.radians(20.0), 0.0], True, False, nt_cfg)
        assert "TERMINATED" in reason and "gay do" in reason
    finally:
        nt_env.close()


def test_mountaincar_demo_presets_and_no_truncate_past_200_steps():
    all_cfgs = mc_demo.resolve_configs("all")
    assert [c.mode for c in all_cfgs] == ["default", "relaxed", "no_truncate"]
    assert all_cfgs[0].goal_position == 0.50 and all_cfgs[0].max_steps == 200
    assert all_cfgs[1].goal_position == -0.35 and all_cfgs[1].max_steps == 500
    assert all_cfgs[2].max_steps is None

    # Verify default truncates at exactly 200 steps
    def_env = mc_demo.build_env(all_cfgs[0], render_mode=None)
    try:
        def_env.reset(seed=42)
        truncated = False
        for _ in range(200):
            _, _, terminated, truncated, _ = def_env.step(1)
            if terminated or truncated:
                break
        assert truncated is True
    finally:
        def_env.close()

    # Verify no_truncate runs past 200 steps without ever setting truncated=True
    nt_env = mc_demo.build_env(all_cfgs[2], render_mode=None)
    try:
        assert nt_env.spec.max_episode_steps is None
        nt_env.reset(seed=42)
        for _ in range(215):
            _, _, terminated, truncated, _ = nt_env.step(1)
            assert truncated is False
            assert terminated is False
        status, _ = mc_demo.get_end_reason(False, False, all_cfgs[2], step_count=215)
        assert "KHONG bi truncate" in status
    finally:
        nt_env.close()


def test_pygame_hud_multimode_smoke(monkeypatch):
    """Verify switching across modes does not crash Pygame display in headless dummy mode."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    cp_demo.run_demo(cp_demo.resolve_configs("all"), n_episodes=1, fps=1000, pause_end_sec=0.0, seed=42)
    mc_demo.run_demo(
        mc_demo.resolve_configs("default") + mc_demo.resolve_configs("relaxed"),
        n_episodes=1,
        fps=1000,
        pause_end_sec=0.0,
        seed=42,
    )
    assert os.environ.get("SDL_VIDEODRIVER") == "dummy"


def test_dp_inference_demo_lookup_headless_and_pygame_smoke(tmp_path: Path, monkeypatch):
    """Verify DP inference demo loads NB=10 tables, performs O(1) lookup, and runs headless & dummy HUD."""
    # Always test with a deterministic synthetic NB=10 dp_solution.npz (works even in clean CI without .npz)
    sol_path = tmp_path / "dp_solution.npz"
    nsa_path = tmp_path / "n_sa.npz"
    total_states = 10**4 + 1
    pi_vi = np.ones(total_states, dtype=np.int64)
    v_vi = np.full(total_states, 50.0, dtype=np.float64)
    v_vi[-1] = 0.0
    np.savez(
        sol_path,
        pi_vi=pi_vi,
        V_vi=v_vi,
        pi_pi_iter=pi_vi,
        V_pi_iter=v_vi,
        pi_pi_spsolve=pi_vi,
        V_pi_spsolve=v_vi,
    )
    np.savez(nsa_path, n_sa=np.full((10**4, 2), 25, dtype=np.int32))

    loaded = dp_demo.load_policies(nb=10, solution_path=sol_path, nsa_path=nsa_path)
    queue = dp_demo.resolve_policy_queue(loaded, "all")
    assert [p.key for p in queue] == ["random", "vi", "pi_iter", "pi_spsolve"]

    results = dp_demo.run_headless(loaded, queue, n_episodes=1, seed=42)
    assert set(results.keys()) == {"random", "vi", "pi_iter", "pi_spsolve"}
    assert results["vi"] == results["pi_iter"] == results["pi_spsolve"]

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    dp_demo.run_demo(loaded, queue[:2], n_episodes=1, fps=1000, pause_end_sec=0.0, seed=42)

    # Also verify real nb_10/dp_solution.npz parity when present locally
    real_sol = dp_demo.default_solution_path(10)
    if real_sol.is_file():
        real_loaded = dp_demo.load_policies(nb=10)
        real_res = dp_demo.run_headless(
            real_loaded,
            dp_demo.resolve_policy_queue(real_loaded, "all"),
            n_episodes=1,
            seed=42,
        )
        assert real_res["vi"] == real_res["pi_iter"] == real_res["pi_spsolve"]
        assert real_res["vi"][0] > real_res["random"][0]
