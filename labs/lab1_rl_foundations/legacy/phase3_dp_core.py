"""Dynamic Programming solvers (Value Iteration, Policy Iteration iterative & spsolve) for Lab 1 Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from labs.lab1_rl_foundations.legacy.model_audit import CARTPOLE_AUDIT_BOUNDS, StateDiscretizer

EvalMethod = Literal["iterative", "spsolve"]


@dataclass(frozen=True)
class DPModel:
    """Row-stochastic tabular MDP with absorbing self-loop TERM state ready for DP."""

    name: str
    nb: int | None
    n_states: int  # S non-terminal states: 0 .. S-1
    terminal_state: int  # S (TERM), total size = S + 1
    n_actions: int
    P: tuple[sparse.csr_matrix, ...]  # Each (S+1, S+1) CSR float64, every row sums to 1.0
    R: np.ndarray  # (S+1, n_actions) float64, R[TERM, :] == 0.0
    n_sa: np.ndarray  # (S, n_actions) int32
    unvisited_sa_count: int
    unvisited_sa_pct: float
    nnz: int
    discretizer: StateDiscretizer | None = None

    @property
    def total_states(self) -> int:
        return self.n_states + 1


@dataclass(frozen=True)
class VIResult:
    """Result and per-sweep convergence log from Value Iteration."""

    V: np.ndarray  # (S+1,)
    pi: np.ndarray  # (S+1,) int64
    Q: np.ndarray  # (S+1, n_actions)
    sweeps: int
    final_delta: float
    converged: bool
    wall_time_sec: float
    sweep_history: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PIResult:
    """Result and outer/inner convergence logs from Policy Iteration."""

    eval_method: EvalMethod
    V: np.ndarray  # (S+1,)
    pi: np.ndarray  # (S+1,) int64
    Q: np.ndarray  # (S+1, n_actions)
    outer_iters: int
    total_inner_sweeps: int
    converged: bool
    wall_time_sec: float
    outer_history: tuple[dict[str, Any], ...]
    sweep_history: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class DPRealEvalResult:
    """Real Gymnasium CartPole-v1 evaluation stats + visited n(s,a) diagnostics."""

    num_episodes: int
    returns: np.ndarray  # (num_episodes,) float64
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    median_return: float
    pct_500: float
    total_steps: int
    visited_nsa: np.ndarray  # int32 array of Phase-2 n_sa[s, a] counts encountered during real eval
    unvisited_step_pct: float
    eval_time_sec: float


def validate_dp_model(model: DPModel, atol: float = 1e-12) -> None:
    """Assert strict DP invariants: shape (S+1, S+1), every row of P sums to 1.0, TERM self-loop & R=0."""
    total = model.total_states
    term = model.terminal_state
    if term != model.n_states:
        raise AssertionError(f"terminal_state ({term}) must equal n_states ({model.n_states}).")
    if model.R.shape != (total, model.n_actions):
        raise AssertionError(f"R shape {model.R.shape} != ({total}, {model.n_actions}).")
    if not np.all(model.R[term, :] == 0.0):
        raise AssertionError(f"R[TERM, :] must be all zeros, got {model.R[term, :]}.")

    for a, p_mat in enumerate(model.P):
        if p_mat.shape != (total, total):
            raise AssertionError(f"P[{a}] shape {p_mat.shape} != ({total}, {total}).")
        row_sums = np.asarray(p_mat.sum(axis=1)).ravel()
        if not np.allclose(row_sums, 1.0, atol=atol):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise AssertionError(f"P[{a}] row sums deviate from 1.0 by max {max_err:.3e}.")
        term_row = p_mat.getrow(term)
        if term_row.nnz != 1 or int(term_row.indices[0]) != term or not np.isclose(term_row.data[0], 1.0, atol=atol):
            raise AssertionError(f"P[{a}] TERM row must be a self-loop of probability 1.0.")


def build_toy_mdp() -> DPModel:
    """Build Step 0 2-state toy MDP (S1, S2 + TERM, R=+1, TERM self-loop) with analytical V*=(4.1727, 2.8777)."""
    p0 = sparse.csr_matrix(
        ([0.5, 0.5, 1.0, 1.0], ([0, 0, 1, 2], [0, 1, 2, 2])),
        shape=(3, 3),
        dtype=np.float64,
    )
    p1 = sparse.csr_matrix(
        ([1.0, 0.5, 0.5, 1.0], ([0, 1, 1, 2], [1, 0, 2, 2])),
        shape=(3, 3),
        dtype=np.float64,
    )
    r_mat = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    n_sa = np.ones((2, 2), dtype=np.int32)
    model = DPModel(
        name="toy_2state",
        nb=None,
        n_states=2,
        terminal_state=2,
        n_actions=2,
        P=(p0, p1),
        R=r_mat,
        n_sa=n_sa,
        unvisited_sa_count=0,
        unvisited_sa_pct=0.0,
        nnz=int(p0.nnz + p1.nnz),
        discretizer=None,
    )
    validate_dp_model(model)
    return model


def load_phase2_dp_model(phase2_nb_dir: Path) -> DPModel:
    """Load read-only Phase 2 sparse counts & n_sa and build a validated row-stochastic DPModel.

    Unvisited (s, a) pairs (n_sa[s, a] == 0) are conservatively mapped to TERM with prob 1.0 and R = 0.0.
    TERM is absorbing with a self-loop of probability 1.0 and R = 0.0.
    """
    nb_dir = Path(phase2_nb_dir)
    meta = json.loads((nb_dir / "metrics.json").read_text(encoding="utf-8"))
    nb = int(meta["discretization"]["nb"])

    discretizer = StateDiscretizer(bins=nb, bounds=CARTPOLE_AUDIT_BOUNDS)
    n_states = discretizer.n_states
    term = discretizer.terminal_state
    total = discretizer.total_states

    with np.load(nb_dir / "n_sa.npz") as n_sa_file:
        n_sa = np.asarray(n_sa_file["n_sa"], dtype=np.int32)
    if n_sa.shape != (n_states, 2):
        raise ValueError(f"Expected n_sa shape ({n_states}, 2), got {n_sa.shape}.")

    p_list: list[sparse.csr_matrix] = []
    r_mat = np.zeros((total, 2), dtype=np.float64)
    unvisited_total = 0

    for a in range(2):
        counts_a = sparse.load_npz(nb_dir / f"counts_a{a}.npz").tocsr().astype(np.float64)
        counts_a.sum_duplicates()
        if counts_a.shape != (total, total):
            raise ValueError(f"Expected counts_a{a} shape ({total}, {total}), got {counts_a.shape}.")

        counts_col = n_sa[:, a]
        visited_states = np.flatnonzero(counts_col > 0)
        unvisited_states = np.flatnonzero(counts_col == 0)
        unvisited_total += int(unvisited_states.size)

        inv_counts = np.zeros(total, dtype=np.float64)
        inv_counts[visited_states] = 1.0 / counts_col[visited_states].astype(np.float64)
        p_visited = (sparse.diags(inv_counts, format="csr") @ counts_a).tocsr()

        fallback_rows = np.concatenate([unvisited_states, np.array([term], dtype=np.int64)])
        fallback_cols = np.full(fallback_rows.shape[0], term, dtype=np.int64)
        fallback_vals = np.ones(fallback_rows.shape[0], dtype=np.float64)
        p_fallback = sparse.csr_matrix((fallback_vals, (fallback_rows, fallback_cols)), shape=(total, total))

        p_a = (p_visited + p_fallback).tocsr()
        p_a.sum_duplicates()
        p_list.append(p_a)

        r_mat[visited_states, a] = 1.0

    unvisited_pct = 100.0 * float(unvisited_total) / float(2 * n_states)
    nnz = sum(int(p.nnz) for p in p_list)

    model = DPModel(
        name=f"cartpole_nb{nb}",
        nb=nb,
        n_states=n_states,
        terminal_state=term,
        n_actions=2,
        P=tuple(p_list),
        R=r_mat,
        n_sa=n_sa,
        unvisited_sa_count=unvisited_total,
        unvisited_sa_pct=unvisited_pct,
        nnz=nnz,
        discretizer=discretizer,
    )
    validate_dp_model(model)
    return model


def compute_q_matrix(model: DPModel, v_vec: np.ndarray, gamma: float) -> np.ndarray:
    """Compute Q(s, a) = R(s, a) + gamma * (P[a] @ V) for all states and actions."""
    q_cols = [model.R[:, a] + gamma * (model.P[a] @ v_vec) for a in range(model.n_actions)]
    return np.column_stack(q_cols)


def compute_state_q_breakdown(
    model: DPModel,
    v_vec: np.ndarray,
    state_id: int,
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Return exact Q(s, a) breakdown for one state (useful for worked student examples like state 5595)."""
    breakdown: dict[str, Any] = {
        "state_id": int(state_id),
        "bin_tuple": list(model.discretizer.decode(state_id)) if model.discretizer is not None else None,
        "V_s": float(v_vec[state_id]),
        "actions": {},
    }
    q_vals: list[float] = []
    for a in range(model.n_actions):
        row = model.P[a].getrow(state_id)
        expected_next_v = float(np.dot(row.data, v_vec[row.indices]))
        r_sa = float(model.R[state_id, a])
        q_sa = r_sa + gamma * expected_next_v
        q_vals.append(q_sa)

        transitions = [
            {
                "next_state": "TERM" if int(s2) == model.terminal_state else int(s2),
                "prob": float(prob),
                "V_next": float(v_vec[s2]),
                "contribution": float(prob * v_vec[s2]),
            }
            for s2, prob in sorted(zip(row.indices, row.data), key=lambda pair: -pair[1])
        ]
        breakdown["actions"][str(a)] = {
            "count_sa": int(model.n_sa[state_id, a]) if state_id < model.n_states else 0,
            "R_sa": r_sa,
            "expected_next_V": expected_next_v,
            "Q_sa": q_sa,
            "term_prob": float(model.P[a][state_id, model.terminal_state]),
            "transitions": transitions,
        }

    breakdown["greedy_action"] = int(np.argmax(q_vals))
    breakdown["q_gap"] = float(abs(q_vals[1] - q_vals[0])) if len(q_vals) == 2 else 0.0
    return breakdown


def value_iteration_dp(
    model: DPModel,
    gamma: float = 0.99,
    eps: float = 1e-6,
    max_iter: int = 10_000,
) -> VIResult:
    """Run Bellman Optimality Value Iteration until max|ΔV| < eps."""
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    t0 = time.perf_counter()
    v_vec = np.zeros(model.total_states, dtype=np.float64)
    n_nonterm = model.n_states
    term = model.terminal_state

    history: list[dict[str, Any]] = []
    converged = False
    final_delta = float("inf")
    sweeps = 0

    for it in range(1, max_iter + 1):
        sweeps = it
        q_mat = compute_q_matrix(model, v_vec, gamma)
        v_new = np.max(q_mat, axis=1)
        v_new[term] = 0.0

        delta = float(np.max(np.abs(v_new - v_vec)))
        v_vec = v_new
        final_delta = delta

        history.append(
            {
                "sweep": it,
                "delta": delta,
                "v_max": float(np.max(v_vec[:n_nonterm])),
                "v_mean": float(np.mean(v_vec[:n_nonterm])),
                "elapsed_sec": time.perf_counter() - t0,
            }
        )
        if delta < eps:
            converged = True
            break

    q_final = compute_q_matrix(model, v_vec, gamma)
    pi = np.argmax(q_final, axis=1).astype(np.int64)
    pi[term] = 0
    wall_time = time.perf_counter() - t0

    return VIResult(
        V=v_vec,
        pi=pi,
        Q=q_final,
        sweeps=sweeps,
        final_delta=final_delta,
        converged=converged,
        wall_time_sec=wall_time,
        sweep_history=tuple(history),
    )


def _build_policy_transition_and_reward(
    model: DPModel,
    pi: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble row-stochastic P_pi (CSR) and R_pi vector for a deterministic policy pi."""
    total = model.total_states
    p_pi = sparse.csr_matrix((total, total), dtype=np.float64)
    for a in range(model.n_actions):
        mask = (pi == a).astype(np.float64)
        if np.any(mask):
            p_pi = p_pi + (sparse.diags(mask, format="csr") @ model.P[a])
    p_pi = p_pi.tocsr()
    r_pi = model.R[np.arange(total), pi]
    return p_pi, r_pi


def policy_iteration_dp(
    model: DPModel,
    gamma: float = 0.99,
    eps: float = 1e-6,
    eval_method: EvalMethod = "iterative",
    eps_eval: float | None = None,
    max_outer: int = 200,
    max_inner: int = 20_000,
    tie_tol: float = 1e-12,
) -> PIResult:
    """Run Policy Iteration (initialized to all a0) with iterative or direct spsolve Policy Evaluation."""
    if eval_method not in ("iterative", "spsolve"):
        raise ValueError(f"eval_method must be 'iterative' or 'spsolve', got {eval_method!r}.")
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")

    eval_tol = eps if eps_eval is None else float(eps_eval)
    t0 = time.perf_counter()

    total = model.total_states
    n_nonterm = model.n_states
    term = model.terminal_state

    pi = np.zeros(total, dtype=np.int64)
    v_vec = np.zeros(total, dtype=np.float64)
    identity_csc = sparse.eye(total, format="csc", dtype=np.float64) if eval_method == "spsolve" else None

    outer_history: list[dict[str, Any]] = []
    sweep_history: list[dict[str, Any]] = []
    total_inner_sweeps = 0
    converged = False
    outer_iters = 0

    for k in range(1, max_outer + 1):
        outer_iters = k
        p_pi, r_pi = _build_policy_transition_and_reward(model, pi)
        v_prev_outer = v_vec.copy()

        if eval_method == "iterative":
            inner_sweeps = 0
            for inner_it in range(1, max_inner + 1):
                inner_sweeps = inner_it
                total_inner_sweeps += 1
                v_next = r_pi + gamma * (p_pi @ v_vec)
                v_next[term] = 0.0
                delta = float(np.max(np.abs(v_next - v_vec)))
                v_vec = v_next
                sweep_history.append(
                    {
                        "total_sweep": total_inner_sweeps,
                        "outer_iter": k,
                        "inner_sweep": inner_it,
                        "delta": delta,
                        "v_max": float(np.max(v_vec[:n_nonterm])),
                        "v_mean": float(np.mean(v_vec[:n_nonterm])),
                        "elapsed_sec": time.perf_counter() - t0,
                    }
                )
                if delta < eval_tol:
                    break
        else:
            assert identity_csc is not None
            lhs = (identity_csc - gamma * p_pi.tocsc()).tocsc()
            v_vec = np.asarray(spsolve(lhs, r_pi), dtype=np.float64)
            v_vec[term] = 0.0
            inner_sweeps = 1
            total_inner_sweeps += 1
            delta_outer_now = float(np.max(np.abs(v_vec - v_prev_outer)))
            sweep_history.append(
                {
                    "total_sweep": total_inner_sweeps,
                    "outer_iter": k,
                    "inner_sweep": 1,
                    "delta": delta_outer_now,
                    "v_max": float(np.max(v_vec[:n_nonterm])),
                    "v_mean": float(np.mean(v_vec[:n_nonterm])),
                    "elapsed_sec": time.perf_counter() - t0,
                }
            )

        delta_v_outer = float(np.max(np.abs(v_vec - v_prev_outer)))

        q_mat = compute_q_matrix(model, v_vec, gamma)
        best_a = np.argmax(q_mat, axis=1).astype(np.int64)
        q_cur = q_mat[np.arange(total), pi]
        q_best = q_mat[np.arange(total), best_a]
        pi_new = np.where((q_best - q_cur) > tie_tol, best_a, pi)
        pi_new[term] = 0

        n_changed = int(np.sum(pi_new[:n_nonterm] != pi[:n_nonterm]))
        outer_history.append(
            {
                "outer_iter": k,
                "inner_sweeps": inner_sweeps,
                "total_sweeps": total_inner_sweeps,
                "n_changed": n_changed,
                "delta_v_outer": delta_v_outer,
                "v_max": float(np.max(v_vec[:n_nonterm])),
                "v_mean": float(np.mean(v_vec[:n_nonterm])),
                "elapsed_sec": time.perf_counter() - t0,
            }
        )

        pi = pi_new
        if n_changed == 0:
            converged = True
            break

    q_final = compute_q_matrix(model, v_vec, gamma)
    wall_time = time.perf_counter() - t0

    return PIResult(
        eval_method=eval_method,
        V=v_vec,
        pi=pi,
        Q=q_final,
        outer_iters=outer_iters,
        total_inner_sweeps=total_inner_sweeps,
        converged=converged,
        wall_time_sec=wall_time,
        outer_history=tuple(outer_history),
        sweep_history=tuple(sweep_history),
    )


def cross_check_dp_results(
    model: DPModel,
    vi_res: VIResult,
    pi_iter_res: PIResult,
    pi_direct_res: PIResult,
) -> dict[str, Any]:
    """Compare VI, PI-iter, and PI-spsolve values and policies for Step 4 verification."""
    s = model.n_states
    max_v_vi_vs_pi_direct = float(np.max(np.abs(vi_res.V[:s] - pi_direct_res.V[:s])))
    max_v_vi_vs_pi_iter = float(np.max(np.abs(vi_res.V[:s] - pi_iter_res.V[:s])))
    max_v_iter_vs_direct = float(np.max(np.abs(pi_iter_res.V[:s] - pi_direct_res.V[:s])))

    same_pi_vi_direct_pct = float(100.0 * np.mean(vi_res.pi[:s] == pi_direct_res.pi[:s]))
    same_pi_vi_iter_pct = float(100.0 * np.mean(vi_res.pi[:s] == pi_iter_res.pi[:s]))
    same_pi_iter_direct_pct = float(100.0 * np.mean(pi_iter_res.pi[:s] == pi_direct_res.pi[:s]))

    diff_mask = vi_res.pi[:s] != pi_direct_res.pi[:s]
    diff_count = int(np.sum(diff_mask))
    max_q_gap_on_diff = 0.0
    if diff_count > 0:
        q_gaps = np.abs(pi_direct_res.Q[:s, 1] - pi_direct_res.Q[:s, 0])
        max_q_gap_on_diff = float(np.max(q_gaps[diff_mask]))

    v_near_100_count = int(np.sum(vi_res.V[:s] >= 99.0))
    v_near_100_pct = float(100.0 * v_near_100_count / s)

    return {
        "max_abs_V_vi_vs_pi_direct": max_v_vi_vs_pi_direct,
        "max_abs_V_vi_vs_pi_iter": max_v_vi_vs_pi_iter,
        "max_abs_V_iter_vs_direct": max_v_iter_vs_direct,
        "same_pi_vi_vs_pi_direct_pct": same_pi_vi_direct_pct,
        "same_pi_vi_vs_pi_iter_pct": same_pi_vi_iter_pct,
        "same_pi_iter_vs_direct_pct": same_pi_iter_direct_pct,
        "diff_pi_vi_vs_pi_direct_count": diff_count,
        "max_q_gap_on_pi_diff": max_q_gap_on_diff,
        "V_vi_max": float(np.max(vi_res.V[:s])),
        "V_pi_direct_max": float(np.max(pi_direct_res.V[:s])),
        "V_near_100_count": v_near_100_count,
        "V_near_100_pct": v_near_100_pct,
    }


def evaluate_dp_policy_real(
    discretizer: StateDiscretizer,
    policy_table: np.ndarray,
    n_sa: np.ndarray,
    env_id: str = "CartPole-v1",
    num_episodes: int = 100,
    seed: int = 42,
    target_return: float = 500.0,
) -> DPRealEvalResult:
    """Evaluate a discrete DP policy on real CartPole-v1, clipping obs into Phase 2 bounds before encoding."""
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")

    lows = np.array([lo for lo, _ in discretizer.bounds], dtype=np.float64)
    highs = np.array([hi for _, hi in discretizer.bounds], dtype=np.float64)

    t0 = time.perf_counter()
    env = gym.make(env_id)
    returns = np.zeros(num_episodes, dtype=np.float64)
    visited_counts: list[int] = []

    try:
        for ep in range(num_episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_ret = 0.0
            while True:
                clipped = np.clip(np.asarray(obs, dtype=np.float64), lows, highs)
                s_id = discretizer.encode(clipped)
                action = int(policy_table[s_id])
                visited_counts.append(int(n_sa[s_id, action]))

                obs, reward, terminated, truncated, _ = env.step(action)
                ep_ret += float(reward)
                if terminated or truncated:
                    break
            returns[ep] = ep_ret
    finally:
        env.close()

    visited_arr = np.asarray(visited_counts, dtype=np.int32)
    unvisited_step_pct = float(100.0 * np.mean(visited_arr == 0)) if visited_arr.size else 0.0
    eval_time = time.perf_counter() - t0

    return DPRealEvalResult(
        num_episodes=num_episodes,
        returns=returns,
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        median_return=float(np.median(returns)),
        pct_500=float(100.0 * np.mean(returns >= target_return)),
        total_steps=int(visited_arr.size),
        visited_nsa=visited_arr,
        unvisited_step_pct=unvisited_step_pct,
        eval_time_sec=eval_time,
    )
