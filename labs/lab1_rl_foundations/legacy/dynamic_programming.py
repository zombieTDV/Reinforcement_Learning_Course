"""Value iteration and policy iteration on a sparse empirical model."""

from dataclasses import dataclass

import numpy as np

from labs.lab1_rl_foundations.legacy.discretized_mdp import EmpiricalMDP


@dataclass
class Plan:
    values: np.ndarray
    policy: np.ndarray
    iterations: int
    evaluation_sweeps: int
    backups: int
    residual: float
    converged: bool
    trace: list[dict]


class BellmanModel:
    """Represent observed source states and only nonzero continuation edges."""

    def __init__(self, model: EmpiricalMDP, gamma: float):
        self.n_states = model.n_states
        self.n_actions = model.n_actions
        self.states = np.array(sorted({state for state, _ in model.counts}), dtype=np.intp)
        index = {state: i for i, state in enumerate(self.states)}
        self.rewards = np.zeros((len(self.states), self.n_actions))
        rows, actions, targets, weights = [], [], [], []
        for (state, action), reward in model.rewards.items():
            row = index[state]
            self.rewards[row, action] = reward
            for successor, count in model.continuation_counts.get((state, action), {}).items():
                if successor in index:
                    rows.append(row)
                    actions.append(action)
                    targets.append(index[successor])
                    weights.append(gamma * count / model.counts[state, action])
        self.rows = np.asarray(rows, dtype=np.intp)
        self.actions = np.asarray(actions, dtype=np.intp)
        self.targets = np.asarray(targets, dtype=np.intp)
        self.weights = np.asarray(weights, dtype=float)
        self.pairs = self.rows * self.n_actions + self.actions

    def action_values(self, values):
        continuation = np.bincount(
            self.pairs, self.weights * values[self.targets], minlength=self.rewards.size,
        )
        return self.rewards + continuation.reshape(self.rewards.shape)

    def evaluate(self, policy, values, tolerance, limit):
        mask = self.actions == policy[self.rows]
        rows, targets, weights = self.rows[mask], self.targets[mask], self.weights[mask]
        rewards = self.rewards[np.arange(len(values)), policy]
        for sweep in range(1, limit + 1):
            updated = rewards + np.bincount(
                rows, weights * values[targets], minlength=len(values),
            )
            delta = _distance(updated, values)
            values = updated
            if delta <= tolerance:
                return values, sweep, True
        return values, limit, False

    def expand(self, values, policy):
        all_values = np.zeros(self.n_states)
        all_policy = np.zeros(self.n_states, dtype=np.int64)
        all_values[self.states] = values
        all_policy[self.states] = policy
        return all_values, all_policy


def _distance(left, right):
    return float(np.max(np.abs(left - right), initial=0.0))


def _validate(gamma, tolerance, *limits):
    if not 0 <= gamma < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected 0 <= gamma < 1 and finite positive tolerance")
    if any(limit < 1 for limit in limits):
        raise ValueError("Iteration limits must be positive")


def solve_vi(model: EmpiricalMDP, gamma=0.99, tolerance=1e-5, max_iterations=2_000):
    """Apply synchronous optimality backups until the Bellman residual meets tolerance."""
    _validate(gamma, tolerance, max_iterations)
    kernel = BellmanModel(model, gamma)
    values = np.zeros(len(kernel.states))
    action_values = kernel.action_values(values)
    trace = []
    backups = kernel.rewards.size
    for iteration in range(1, max_iterations + 1):
        values = action_values.max(axis=1)
        action_values = kernel.action_values(values)
        backups += kernel.rewards.size
        residual = _distance(action_values.max(axis=1), values)
        trace.append({"iteration": iteration, "backups": backups, "residual": residual})
        if residual <= tolerance:
            break
    values, policy = kernel.expand(values, action_values.argmax(axis=1))
    return Plan(values, policy, iteration, 0, backups, residual, residual <= tolerance, trace)


def solve_pi(model: EmpiricalMDP, gamma=0.99, tolerance=1e-5, max_iterations=100,
             max_evaluation_sweeps=2_000):
    """Evaluate the current policy, then improve it until stable or a limit is reached."""
    _validate(gamma, tolerance, max_iterations, max_evaluation_sweeps)
    kernel = BellmanModel(model, gamma)
    values = np.zeros(len(kernel.states))
    policy = np.zeros(len(values), dtype=np.int64)
    trace = []
    total_sweeps = 0
    backups = 0
    converged = False
    for iteration in range(1, max_iterations + 1):
        values, sweeps, evaluated = kernel.evaluate(
            policy, values, tolerance, max_evaluation_sweeps,
        )
        total_sweeps += sweeps
        action_values = kernel.action_values(values)
        backups += sweeps * len(values) + kernel.rewards.size
        residual = _distance(action_values.max(axis=1), values)
        trace.append({"iteration": iteration, "backups": backups, "residual": residual})
        improved = action_values.argmax(axis=1)
        current = action_values[np.arange(len(values)), policy]
        gain = action_values.max(axis=1) - current
        improved[gain <= 1e-12] = policy[gain <= 1e-12]
        stable = np.array_equal(improved, policy)
        if stable:
            converged = evaluated and residual <= tolerance
            break
        if iteration < max_iterations:
            policy = improved
    values, policy = kernel.expand(values, policy)
    return Plan(values, policy, iteration, total_sweeps, backups, residual, converged, trace)


def value_iteration(model, gamma=0.99, tolerance=1e-5, max_iterations=2_000):
    plan = solve_vi(model, gamma, tolerance, max_iterations)
    return plan.values, plan.policy, plan.iterations


def policy_iteration(model, gamma=0.99, tolerance=1e-5, max_iterations=100):
    plan = solve_pi(model, gamma, tolerance, max_iterations)
    return plan.values, plan.policy, plan.iterations
