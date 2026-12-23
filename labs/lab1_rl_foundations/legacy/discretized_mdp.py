"""Sample-based tabular model for discretized CartPole observations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from labs.lab1_rl_foundations.legacy.config import (
    DEFAULT_DISCRETIZATION_HIGH,
    DEFAULT_DISCRETIZATION_LOW,
)


@dataclass
class EmpiricalMDP:
    """Sparse transition counts and mean rewards indexed by (state, action)."""

    n_states: int
    n_actions: int
    transitions: dict[tuple[int, int], dict[int, int]]
    continuation_counts: dict[tuple[int, int], dict[int, int]]
    rewards: dict[tuple[int, int], float]
    counts: dict[tuple[int, int], int]
    samples: int

    def transition_probabilities(self, state: int, action: int) -> dict[int, float]:
        key = state, action
        return {successor: count / self.counts[key]
                for successor, count in self.transitions.get(key, {}).items()}


class CartPoleDiscretizer:
    """Map CartPole's four continuous coordinates into an equal-width grid."""

    def __init__(
        self,
        bins: int = 10,
        low: tuple[float, ...] = DEFAULT_DISCRETIZATION_LOW,
        high: tuple[float, ...] = DEFAULT_DISCRETIZATION_HIGH,
    ) -> None:
        if bins < 2:
            raise ValueError("bins must be at least 2")
        low_arr = np.asarray(low, dtype=np.float64)
        high_arr = np.asarray(high, dtype=np.float64)
        if low_arr.shape != (4,) or high_arr.shape != (4,) or not np.all(low_arr < high_arr):
            raise ValueError("Expected 4D discretization bounds with low < high")
        self.bins = bins
        self.low = low_arr
        self.high = high_arr
        self.n_states = bins**4
        self._scale = bins / (self.high - self.low)

    def encode(self, observation: np.ndarray) -> int:
        """Clip out-of-range velocities and encode a four-dimensional bin tuple."""
        indices = np.clip((observation - self.low) * self._scale, 0, self.bins - 1)
        i, j, k, m = map(int, indices)
        return ((i * self.bins + j) * self.bins + k) * self.bins + m

    def decode(self, state: int) -> tuple[int, int, int, int]:
        if not 0 <= state < self.n_states:
            raise ValueError(f"Invalid CartPole state index: {state}")
        state, angular_velocity = divmod(state, self.bins)
        state, angle = divmod(state, self.bins)
        position, velocity = divmod(state, self.bins)
        return position, velocity, angle, angular_velocity


def collect_empirical_model(env: Any, discretizer: CartPoleDiscretizer,
                            episodes: int, seed: int) -> EmpiricalMDP:
    """Collect random-policy transitions; terminated transitions have no bootstrap."""
    env.action_space.seed(seed)
    next_counts: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    continuation_counts: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    reward_sums: dict[tuple[int, int], float] = defaultdict(float)
    counts: dict[tuple[int, int], int] = defaultdict(int)
    samples = 0
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        while True:
            state = discretizer.encode(observation)
            action = int(env.action_space.sample())
            next_observation, reward, terminated, truncated, _ = env.step(action)
            next_state = discretizer.encode(next_observation)
            key = (state, action)
            reward_sums[key] += float(reward)
            counts[key] += 1
            next_counts[key][next_state] += 1
            if not terminated:
                continuation_counts[key][next_state] += 1
            samples += 1
            observation = next_observation
            if terminated or truncated:
                break
    transitions = {key: dict(values) for key, values in next_counts.items()}
    rewards = {key: reward_sums[key] / count for key, count in counts.items()}
    continuations = {key: dict(values) for key, values in continuation_counts.items()}
    return EmpiricalMDP(discretizer.n_states, int(env.action_space.n), transitions,
                        continuations, rewards, dict(counts), samples)


def evaluate_model_fit(env: Any, discretizer: CartPoleDiscretizer, model: EmpiricalMDP,
                       episodes: int, seed: int) -> dict[str, float | int]:
    """Measure held-out one-step prediction accuracy and reward MAE on covered pairs."""
    env.action_space.seed(seed)
    covered = 0
    total = 0
    correct = 0
    unseen_successors = 0
    reward_error = 0.0
    brier_error = 0.0
    predictions = {}
    for state, action in model.counts:
        probabilities = model.transition_probabilities(state, action)
        mode = min(probabilities, key=lambda successor: (-probabilities[successor], successor))
        predictions[state, action] = mode, probabilities, sum(p**2 for p in probabilities.values())
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        while True:
            state = discretizer.encode(observation)
            action = int(env.action_space.sample())
            next_observation, reward, terminated, truncated, _ = env.step(action)
            key = (state, action)
            total += 1
            if key in predictions:
                mode, probabilities, squared_mass = predictions[key]
                actual = discretizer.encode(next_observation)
                probability = probabilities.get(actual, 0.0)
                correct += actual == mode
                unseen_successors += probability == 0.0
                brier_error += 1.0 + squared_mass - 2.0 * probability
                reward_error += abs(model.rewards[key] - float(reward))
                covered += 1
            observation = next_observation
            if terminated or truncated:
                break
    return {
        "held_out_transitions": total,
        "covered_transitions": covered,
        "pair_coverage": covered / total if total else None,
        "next_state_top1_accuracy": correct / covered if covered else None,
        "unseen_successor_rate": unseen_successors / covered if covered else None,
        "transition_brier_score": brier_error / covered if covered else None,
        "reward_mean_absolute_error": reward_error / covered if covered else None,
    }
