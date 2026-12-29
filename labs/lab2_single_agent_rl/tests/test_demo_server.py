"""Kiểm tra server của demo: bản tốt nhất, chơi từng bước, train, dừng, đặt lại, dữ liệu sai."""

import time

import numpy as np
import pytest

from labs.lab2_single_agent_rl.demo import server
from labs.lab2_single_agent_rl.src.run_lab2 import ALGORITHMS, FROZENLAKE_8X8_CONFIG

QUICK = {"episodes": 300, "alpha": 0.1, "alpha_end": 0.05, "gamma": 0.9, "epsilon_start": 1.0,
         "epsilon_min": 0.01, "epsilon_decay": 0.99, "seed": 1}


@pytest.fixture
def call():
    server.SESSIONS.clear()
    return lambda path, **body: server.handle_api("/api/" + path, {"session": "test-session", **body})


def wait_for_training(call):
    for _ in range(600):
        status = call("train_status")
        if status["status"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("train không kết thúc")


@pytest.mark.parametrize("mode_key", server.MODES)
def test_map_layout_matches_environment(mode_key):
    mode = server.MODES[mode_key]
    env = mode.make_env()
    assert len(mode.cells) == env.observation_space.n
    assert env.reset(seed=0)[0] == mode.cells.index("S")
    if mode_key != "cliff":
        assert mode.cells == b"".join(env.unwrapped.desc.ravel()).decode()


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("mode_key,minimum", [
    ("lake4_dry", 1.0), ("lake4_slippery", 0.68), ("lake8_slippery", 0.84), ("cliff", 1.0)])
def test_best_tables_win(mode_key, minimum, algorithm):
    table = server.load_best_table(mode_key, algorithm)
    assert server.evaluate_player(mode_key, table, 0.0, 1000 if "slippery" in mode_key else 5)["win_rate"] >= minimum


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_best_params_reproduce_bundled_cliff_table(algorithm):
    config = server.build_config(server.best_params("cliff", algorithm))
    result = ALGORITHMS[algorithm](server.MODES["cliff"].make_env(), config)
    np.testing.assert_array_equal(result.q_table, server.load_best_table("cliff", algorithm))


def test_build_config_matches_8x8_schedule():
    config = server.build_config(server.best_params("lake8_slippery", "SARSA"))
    assert config.alpha_decay == pytest.approx(FROZENLAKE_8X8_CONFIG.alpha_decay, abs=1e-15)
    assert config.alpha_min == FROZENLAKE_8X8_CONFIG.alpha_min


def test_human_reaches_goal_then_game_is_closed(call):
    call("reset", mode="lake4_dry")
    for action in (2, 2, 1, 1, 1, 2):
        move = call("step", player="human", action=action)
    assert move["won"] and move["finished"] and move["state"] == 15
    with pytest.raises(server.ApiError):
        call("step", player="human", action=0)


def test_cliff_fall_returns_to_start(call):
    call("reset", mode="cliff")
    move = call("step", player="human", action=1)
    assert move["fell"] and not move["finished"] and move["state"] == 36 and move["reward"] == -100


def test_train_then_restore_best(call):
    choice = {"mode": "lake4_dry", "algorithm": "Q-learning"}
    best = call("agent", **choice)
    call("train", **choice, params=QUICK)
    assert wait_for_training(call)["done"] == QUICK["episodes"]
    trained = call("agent", **choice)
    assert trained["source"] == "trained" and trained["q"] != best["q"]
    assert call("best", **choice) == best


def test_stop_training(call):
    choice = {"mode": "lake8_slippery", "algorithm": "SARSA"}
    call("train", **choice, params={**QUICK, "episodes": 200_000})
    with pytest.raises(server.ApiError):
        call("train", **choice, params=QUICK)
    call("train_stop")
    status = wait_for_training(call)
    assert status["status"] == "stopped" and status["done"] < 200_000


@pytest.mark.parametrize("bad", [
    {"alpha": 0}, {"gamma": 2}, {"episodes": 1.5e9}, {"episodes": 10.5}, {"seed": "x"},
    {"epsilon_decay": float("nan")}, {"alpha_end": 0.5}, {"epsilon_start": 0.0}])
def test_rejects_bad_params(bad):
    with pytest.raises(server.ApiError):
        server.parse_params({**QUICK, **bad})
