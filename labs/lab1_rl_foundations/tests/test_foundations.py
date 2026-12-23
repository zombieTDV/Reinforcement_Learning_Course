"""Fast unit tests for Lab 1's tabular core."""

import numpy as np

from labs.lab1_rl_foundations.legacy.discretized_mdp import CartPoleDiscretizer, EmpiricalMDP
from labs.lab1_rl_foundations.legacy.dynamic_programming import policy_iteration, value_iteration


def test_cartpole_discretizer_covers_grid_and_clips_extremes():
    discretizer = CartPoleDiscretizer(bins=10)
    assert discretizer.n_states == 10_000
    assert 0 <= discretizer.encode(np.zeros(4)) < 10_000
    assert discretizer.encode(np.array([100.0, 100.0, 10.0, 100.0])) == 9_999


def test_value_and_policy_iteration_agree_on_tiny_mdp():
    model = EmpiricalMDP(
        n_states=2,
        n_actions=2,
        transitions={(0, 0): {0: 1}, (0, 1): {1: 1}, (1, 0): {}, (1, 1): {}},
        continuation_counts={(0, 0): {0: 1}, (0, 1): {1: 1}, (1, 0): {}, (1, 1): {}},
        rewards={(0, 0): 0.0, (0, 1): 1.0, (1, 0): 0.0, (1, 1): 0.0},
        counts={(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 1},
        samples=4,
    )
    vi_values, vi_policy, _ = value_iteration(model, gamma=0.9)
    pi_values, pi_policy, _ = policy_iteration(model, gamma=0.9)
    assert vi_policy[0] == pi_policy[0] == 1
    np.testing.assert_allclose(vi_values, pi_values, atol=1e-4)
