"""Kiểm tra từng mảnh nhỏ của Lab 2: ε-greedy, công thức cập nhật, vòng train, Value Iteration."""

import numpy as np
import pytest

from labs.lab2_single_agent_rl.src.common import TrainConfig, is_fall, make_frozenlake
from labs.lab2_single_agent_rl.src.evaluation import evaluate_greedy_policy, greedy_path
from labs.lab2_single_agent_rl.src.exploration import (
    decay_epsilon,
    epsilon_greedy_action,
    greedy_action,
)
from labs.lab2_single_agent_rl.src.q_learning import q_learning_update, train_q_learning
from labs.lab2_single_agent_rl.src.sarsa import sarsa_update, train_sarsa
from labs.lab2_single_agent_rl.src.value_iteration import optimal_state_values


# ---------------- ε-greedy ----------------

def test_greedy_picks_best_action():
    q = np.array([[0.1, 0.9, 0.3, 0.2]])
    rng = np.random.default_rng(0)
    assert all(greedy_action(q, 0, rng) == 1 for _ in range(20))


def test_greedy_breaks_ties_randomly():
    """Khi Q toàn 0, mọi hành động đều phải có cơ hội được chọn (không thiên về LEFT)."""
    q = np.zeros((1, 4))
    rng = np.random.default_rng(0)
    chosen = {greedy_action(q, 0, rng) for _ in range(200)}
    assert chosen == {0, 1, 2, 3}


def test_epsilon_zero_is_greedy_and_epsilon_one_is_random():
    q = np.array([[0.0, 0.0, 5.0, 0.0]])
    rng = np.random.default_rng(0)
    assert all(epsilon_greedy_action(q, 0, 0.0, rng) == 2 for _ in range(50))
    random_choices = [epsilon_greedy_action(q, 0, 1.0, rng) for _ in range(400)]
    assert set(random_choices) == {0, 1, 2, 3}


def test_decay_epsilon_never_below_minimum():
    eps = 1.0
    for _ in range(10_000):
        eps = decay_epsilon(eps, 0.99, 0.05)
    assert eps == pytest.approx(0.05)


# ---------------- Công thức cập nhật ----------------

def test_q_learning_update_uses_max_of_next_state():
    q = np.zeros((2, 2))
    q[1] = [0.2, 0.8]  # max Q(s'=1, ·) = 0.8
    q_learning_update(q, state=0, action=0, reward=0.0, next_state=1, terminated=False,
                      alpha=0.5, gamma=0.9)
    # Q(0,0) = 0 + 0.5 * (0 + 0.9 * 0.8 - 0) = 0.36
    assert q[0, 0] == pytest.approx(0.36)


def test_sarsa_update_uses_next_action_not_max():
    q = np.zeros((2, 2))
    q[1] = [0.2, 0.8]
    sarsa_update(q, state=0, action=0, reward=0.0, next_state=1, next_action=0,
                 terminated=False, alpha=0.5, gamma=0.9)
    # Dùng Q(s'=1, a'=0) = 0.2 chứ KHÔNG phải max = 0.8: 0.5 * 0.9 * 0.2 = 0.09
    assert q[0, 0] == pytest.approx(0.09)


@pytest.mark.parametrize("update", ["q", "sarsa"])
def test_terminal_state_does_not_bootstrap(update):
    q = np.zeros((2, 2))
    q[1] = [100.0, 100.0]  # giá trị "rác" ở trạng thái kết thúc, không được dùng
    if update == "q":
        q_learning_update(q, 0, 0, 1.0, 1, terminated=True, alpha=1.0, gamma=0.9)
    else:
        sarsa_update(q, 0, 0, 1.0, 1, 0, terminated=True, alpha=1.0, gamma=0.9)
    assert q[0, 0] == pytest.approx(1.0)


def test_is_fall():
    assert is_fall(0.0, terminated=True)          # FrozenLake: rơi hố
    assert not is_fall(1.0, terminated=True)      # FrozenLake: tới GOAL
    assert not is_fall(0.0, terminated=False)     # FrozenLake: bước bình thường
    assert is_fall(-100.0, terminated=False)      # CliffWalking: rơi vực
    assert not is_fall(-1.0, terminated=True)     # CliffWalking: tới GOAL


# ---------------- Train end-to-end ----------------

@pytest.mark.parametrize("train", [train_q_learning, train_sarsa])
def test_learns_shortest_path_on_deterministic_lake(train):
    config = TrainConfig(episodes=2_000, epsilon_decay=0.995, eval_every=500, eval_episodes=20)
    result = train(make_frozenlake("4x4", False), config, eval_env=make_frozenlake("4x4", False))

    metrics = evaluate_greedy_policy(make_frozenlake("4x4", False), result.q_table, 50, seed=1)
    assert metrics["win_rate"] == 1.0
    assert metrics["mean_length"] == 6  # đường ngắn nhất từ ô 0 tới ô 15 cần đúng 6 bước
    assert greedy_path(make_frozenlake("4x4", False), result.q_table)[-1] == 15
    assert len(result.eval_win_rate) == 4 and len(result.q_snapshots) == 4


def test_training_is_reproducible_with_same_seed():
    config = TrainConfig(episodes=300, seed=7, eval_every=100, eval_episodes=10)
    a = train_sarsa(make_frozenlake("4x4", True), config, make_frozenlake("4x4", True))
    b = train_sarsa(make_frozenlake("4x4", True), config, make_frozenlake("4x4", True))
    np.testing.assert_array_equal(a.q_table, b.q_table)
    np.testing.assert_array_equal(a.episode_rewards, b.episode_rewards)


@pytest.mark.parametrize("train", [train_q_learning, train_sarsa])
def test_alpha_decay_reaches_zero_and_stops_learning(train):
    """alpha_decay = 0 thì chỉ episode đầu được học; các episode sau có α = 0, Q giữ nguyên."""
    env = make_frozenlake("4x4", False)
    config = TrainConfig(episodes=300, epsilon_decay=1.0, alpha_decay=0.0, eval_every=1, eval_episodes=1)
    result = train(env, config, eval_env=make_frozenlake("4x4", False))
    np.testing.assert_array_equal(result.q_snapshots[0], result.q_table)

    fixed = train(make_frozenlake("4x4", False), TrainConfig(episodes=300, epsilon_decay=1.0))
    assert fixed.q_table.max() > 0  # α cố định (mặc định) thì vẫn học được


# ---------------- Value Iteration (đáp án chuẩn để kiểm tra hội tụ) ----------------

def test_value_iteration_on_deterministic_lake():
    v_star = optimal_state_values(make_frozenlake("4x4", False), gamma=0.99)
    # Từ START cần 6 bước, reward +1 nhận ở bước thứ 6, nên V*(0) = γ^5.
    assert v_star[0] == pytest.approx(0.99 ** 5)
    assert v_star[15] == 0.0  # GOAL là trạng thái kết thúc
