"""Lab 1 Phase 2 core: StateDiscretizer (mixed-radix + TERM), raw CartPole transition sampling,
empirical Model-Based MDP estimation (P_hat, R_hat), coverage vs lambda (Q1),
and pure model rollout validation (Q2) — strictly no DP or Value Iteration.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import scipy
from scipy import sparse, stats

SamplingMode = Literal["uniform", "rollout"]

# Exact physical constants from gymnasium.envs.classic_control.CartPoleEnv
_GRAVITY: float = 9.8
_MASSCART: float = 1.0
_MASSPOLE: float = 0.1
_TOTAL_MASS: float = _MASSPOLE + _MASSCART
_LENGTH: float = 0.5
_POLEMASS_LENGTH: float = _MASSPOLE * _LENGTH
_FORCE_MAG: float = 10.0
_TAU: float = 0.02
_X_THRESHOLD: float = 2.4
CARTPOLE_THETA_THRESHOLD_DEG: float = 12.0
CARTPOLE_THETA_THRESHOLD_RAD: float = math.radians(CARTPOLE_THETA_THRESHOLD_DEG)

CARTPOLE_AUDIT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-_X_THRESHOLD, _X_THRESHOLD),
    (-3.0, 3.0),
    (-CARTPOLE_THETA_THRESHOLD_RAD, CARTPOLE_THETA_THRESHOLD_RAD),
    (-3.0, 3.0),
)

_CARTPOLE_INIT_LOW: float = -0.05
_CARTPOLE_INIT_HIGH: float = 0.05
_BOUNDS_CAST_TOL: float = 1e-5


class StateDiscretizer:
    """Discretize continuous vector states into 0-indexed bin tuples and flat mixed-radix IDs.

    Maps continuous observations into ``[0, n_states - 1]`` and reserves index
    ``terminal_state = n_states`` for the absorbing terminal state ``TERM``.
    """

    def __init__(
        self,
        bins: int | Sequence[int],
        bounds: Sequence[tuple[float, float]] = CARTPOLE_AUDIT_BOUNDS,
    ) -> None:
        self.bounds: tuple[tuple[float, float], ...] = tuple((float(lo), float(hi)) for lo, hi in bounds)
        if not self.bounds:
            raise ValueError("bounds must be non-empty.")

        if isinstance(bins, int):
            self.bins: tuple[int, ...] = tuple(int(bins) for _ in self.bounds)
        else:
            self.bins = tuple(int(b) for b in bins)

        if len(self.bins) != len(self.bounds):
            raise ValueError(
                f"Length of bins ({len(self.bins)}) must match length of bounds ({len(self.bounds)})."
            )

        for dim, (nb, (lo, hi)) in enumerate(zip(self.bins, self.bounds, strict=True)):
            if nb < 2:
                raise ValueError(f"Each dimension needs at least 2 bins, got bins[{dim}]={nb}.")
            if lo >= hi:
                raise ValueError(f"Lower bound must be < upper bound at dim {dim}, got ({lo}, {hi}).")

        self.ndim: int = len(self.bins)
        self.edges: tuple[np.ndarray, ...] = tuple(
            np.linspace(lo, hi, nb + 1, dtype=np.float64)[1:-1]
            for nb, (lo, hi) in zip(self.bins, self.bounds, strict=True)
        )

        strides = [1] * self.ndim
        for i in range(self.ndim - 2, -1, -1):
            strides[i] = strides[i + 1] * self.bins[i + 1]
        self.strides: tuple[int, ...] = tuple(strides)
        self._strides_arr = np.asarray(self.strides, dtype=np.int64)

        self.n_states: int = int(np.prod(self.bins))
        self.terminal_state: int = self.n_states
        self.total_states: int = self.n_states + 1

    def encode_tuple(self, obs: np.ndarray | Sequence[float]) -> tuple[int, ...]:
        """Map one continuous state vector to its 0-indexed bin tuple."""
        arr = np.asarray(obs, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.ndim:
            raise ValueError(f"Expected 1D observation of length {self.ndim}, got shape {arr.shape}.")
        return tuple(
            int(np.digitize(arr[dim], self.edges[dim], right=False))
            for dim in range(self.ndim)
        )

    def encode(self, obs: np.ndarray | Sequence[float]) -> int:
        """Map one continuous state vector to a flat state index in ``[0, n_states - 1]``."""
        bin_tuple = self.encode_tuple(obs)
        return int(sum(idx * stride for idx, stride in zip(bin_tuple, self.strides, strict=True)))

    def encode_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        """Vectorized encoding of a 2D array ``(N, ndim)`` into int64 flat state IDs ``(N,)``."""
        arr = np.asarray(obs_batch, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.ndim:
            raise ValueError(f"Expected 2D array of shape (N, {self.ndim}), got {arr.shape}.")
        state_ids = np.zeros(arr.shape[0], dtype=np.int64)
        for dim in range(self.ndim):
            bin_idx = np.searchsorted(self.edges[dim], arr[:, dim], side="right")
            state_ids += bin_idx * self._strides_arr[dim]
        return state_ids

    def decode(self, state_id: int) -> tuple[int, ...]:
        """Inverse map from flat state ID to bin tuple (returns all -1s for ``terminal_state``)."""
        if state_id == self.terminal_state:
            return tuple(-1 for _ in range(self.ndim))
        if not (0 <= state_id < self.n_states):
            raise ValueError(f"state_id {state_id} out of valid range [0, {self.n_states}].")
        return tuple(int(i) for i in np.unravel_index(state_id, self.bins))


def step_cartpole_batch(
    states: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step a batch of CartPole-v1 states using exact Euler dynamics from Gymnasium CartPoleEnv."""
    arr = np.asarray(states, dtype=np.float64)
    act = np.asarray(actions, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"states must have shape (N, 4), got {arr.shape}.")
    if act.ndim != 1 or act.shape[0] != arr.shape[0]:
        raise ValueError(f"actions must have shape ({arr.shape[0]},), got {act.shape}.")

    x, x_dot, theta, theta_dot = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    force = np.where(act == 1, _FORCE_MAG, -_FORCE_MAG)
    costheta = np.cos(theta)
    sintheta = np.sin(theta)

    temp = (force + _POLEMASS_LENGTH * np.square(theta_dot) * sintheta) / _TOTAL_MASS
    thetaacc = (_GRAVITY * sintheta - costheta * temp) / (
        _LENGTH * (4.0 / 3.0 - _MASSPOLE * np.square(costheta) / _TOTAL_MASS)
    )
    xacc = temp - _POLEMASS_LENGTH * thetaacc * costheta / _TOTAL_MASS

    next_x = x + _TAU * x_dot
    next_x_dot = x_dot + _TAU * xacc
    next_theta = theta + _TAU * theta_dot
    next_theta_dot = theta_dot + _TAU * thetaacc

    next_states = np.column_stack((next_x, next_x_dot, next_theta, next_theta_dot))
    terminated = (
        (next_x < -_X_THRESHOLD)
        | (next_x > _X_THRESHOLD)
        | (next_theta < -CARTPOLE_THETA_THRESHOLD_RAD)
        | (next_theta > CARTPOLE_THETA_THRESHOLD_RAD)
    )
    rewards = np.ones(arr.shape[0], dtype=np.float64)
    return next_states, rewards, terminated


def sample_cartpole_transitions(
    n_samples: int,
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_AUDIT_BOUNDS,
    seed: int = 42,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``n_samples`` uniform-state CartPole-v1 transitions ``(s, a, r, s2, terminated)``."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")

    generator = rng if rng is not None else np.random.default_rng(seed)
    lows = np.array([lo for lo, _ in bounds], dtype=np.float64)
    highs = np.array([hi for _, hi in bounds], dtype=np.float64)

    states = generator.uniform(lows, highs, size=(n_samples, len(bounds)))
    actions = generator.integers(0, 2, size=n_samples, dtype=np.int64)
    next_states, rewards, terminated = step_cartpole_batch(states, actions)
    return states, actions, rewards, next_states, terminated


@dataclass(frozen=True)
class RawTransitionDataset:
    """Immutable in-memory container for continuous CartPole-v1 raw transitions."""

    s: np.ndarray  # float32, (N, 4)
    a: np.ndarray  # uint8, (N,)
    r: np.ndarray  # float32, (N,)
    s2: np.ndarray  # float32, (N, 4)
    terminated: np.ndarray  # bool, (N,)

    @property
    def n_samples(self) -> int:
        return int(self.a.shape[0])


@dataclass(frozen=True)
class RawDatasetFiles:
    """Paths and metadata returned after saving or loading the raw dataset."""

    npz_path: Path
    meta_path: Path
    sha256_path: Path
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EmpiricalModelAudit:
    """Empirical sparse MDP (counts, P_hat, R_hat) and coverage/SE diagnostics without DP."""

    discretizer: StateDiscretizer
    counts: tuple[sparse.csr_matrix, ...]
    P: tuple[sparse.csr_matrix, ...]
    R: tuple[np.ndarray, ...]
    n_sa: np.ndarray  # int32, (NB^4, 2)
    n_samples: int
    lam: float
    nnz: int
    visited_sa: int
    coverage_pct: float
    coverage_theory_pct: float
    coverage_ge10_pct: float
    n_min: int
    n_median: float
    se_mean: float
    se_worst: float | None
    r_hat_min: float
    r_hat_mean: float
    r_hat_max: float


@dataclass(frozen=True)
class ModelRolloutResult:
    """Distribution of episode lengths simulated purely inside P_hat (no Bellman, no V, no env.step)."""

    num_episodes: int
    lengths: np.ndarray  # float64, (num_episodes,)
    term_stops: int
    unseen_stops: int
    max_step_stops: int

    @property
    def unseen_stop_pct(self) -> float:
        return 100.0 * self.unseen_stops / float(self.num_episodes)


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit_hash(cwd: Path | None = None) -> str:
    """Return current HEAD git commit hash, or 'unknown' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sample_rollout_transitions(
    n_samples: int,
    seed: int = 42,
    env_id: str = "CartPole-v1",
) -> RawTransitionDataset:
    """Collect n_samples continuous transitions via random policy rollouts on Gymnasium."""
    env = gym.make(env_id)
    rng = np.random.default_rng(seed)

    s_buf = np.empty((n_samples, 4), dtype=np.float32)
    a_buf = np.empty(n_samples, dtype=np.uint8)
    r_buf = np.empty(n_samples, dtype=np.float32)
    s2_buf = np.empty((n_samples, 4), dtype=np.float32)
    term_buf = np.empty(n_samples, dtype=bool)

    idx = 0
    ep = 0
    try:
        while idx < n_samples:
            obs, _ = env.reset(seed=seed + ep)
            ep += 1
            while idx < n_samples:
                action = int(rng.integers(0, 2))
                next_obs, reward, terminated, truncated, _ = env.step(action)
                s_buf[idx] = obs
                a_buf[idx] = action
                r_buf[idx] = float(reward)
                s2_buf[idx] = next_obs
                term_buf[idx] = bool(terminated)
                idx += 1
                obs = next_obs
                if terminated or truncated:
                    break
    finally:
        env.close()

    return RawTransitionDataset(s=s_buf, a=a_buf, r=r_buf, s2=s2_buf, terminated=term_buf)


def generate_raw_cartpole_dataset(
    n_samples: int = 500_000,
    sampling: SamplingMode = "uniform",
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_AUDIT_BOUNDS,
    seed: int = 42,
    chunk_size: int = 500_000,
) -> RawTransitionDataset:
    """Generate n_samples continuous CartPole-v1 transitions under 'uniform' or 'rollout' sampling."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")
    if sampling not in ("uniform", "rollout"):
        raise ValueError(f"sampling must be 'uniform' or 'rollout', got {sampling!r}.")

    if sampling == "rollout":
        return _sample_rollout_transitions(n_samples=n_samples, seed=seed)

    rng = np.random.default_rng(seed)
    s_buf = np.empty((n_samples, 4), dtype=np.float32)
    a_buf = np.empty(n_samples, dtype=np.uint8)
    r_buf = np.empty(n_samples, dtype=np.float32)
    s2_buf = np.empty((n_samples, 4), dtype=np.float32)
    term_buf = np.empty(n_samples, dtype=bool)

    offset = 0
    while offset < n_samples:
        batch_n = min(chunk_size, n_samples - offset)
        s_f64, a_i64, r_f64, s2_f64, term_b = sample_cartpole_transitions(
            n_samples=batch_n,
            bounds=bounds,
            rng=rng,
        )
        end = offset + batch_n
        s_buf[offset:end] = s_f64.astype(np.float32)
        a_buf[offset:end] = a_i64.astype(np.uint8)
        r_buf[offset:end] = r_f64.astype(np.float32)
        s2_buf[offset:end] = s2_f64.astype(np.float32)
        term_buf[offset:end] = term_b
        offset = end

    return RawTransitionDataset(s=s_buf, a=a_buf, r=r_buf, s2=s2_buf, terminated=term_buf)


def validate_raw_dataset(
    dataset: RawTransitionDataset,
    sampling: SamplingMode,
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_AUDIT_BOUNDS,
) -> dict[str, Any]:
    """Run strict sanity checks on raw transitions (r == 1.0, finite, bounds) and return summary stats."""
    n = dataset.n_samples
    if n <= 0:
        raise ValueError("Dataset must contain at least 1 transition.")
    if dataset.s.shape != (n, 4) or dataset.s2.shape != (n, 4):
        raise ValueError(f"Invalid state shapes: s={dataset.s.shape}, s2={dataset.s2.shape}, expected ({n}, 4).")
    if dataset.r.shape != (n,) or dataset.terminated.shape != (n,):
        raise ValueError("Mismatched 1D array lengths in RawTransitionDataset.")

    if not (np.all(np.isfinite(dataset.s)) and np.all(np.isfinite(dataset.s2)) and np.all(np.isfinite(dataset.r))):
        raise ValueError("Dataset contains NaN or Inf values.")
    if not np.all(dataset.r == 1.0):
        raise ValueError(
            f"Expected all CartPole-v1 rewards == 1.0, got min={float(np.min(dataset.r))}, max={float(np.max(dataset.r))}."
        )
    if not np.all((dataset.a == 0) | (dataset.a == 1)):
        raise ValueError("Actions must belong strictly to {0, 1}.")

    out_of_bounds_dims: dict[str, float] = {}
    dim_names = ("x", "x_dot", "theta", "theta_dot")
    for dim, (name, (lo, hi)) in enumerate(zip(dim_names, bounds, strict=True)):
        col = dataset.s[:, dim]
        oob_mask = (col < lo - _BOUNDS_CAST_TOL) | (col > hi + _BOUNDS_CAST_TOL)
        out_of_bounds_dims[name] = float(100.0 * np.mean(oob_mask))
        if sampling == "uniform" and np.any(oob_mask):
            raise ValueError(
                f"Uniform dataset state dim '{name}' out of bounds [{lo}, {hi}]: "
                f"min={float(np.min(col))}, max={float(np.max(col))}."
            )
        if sampling == "rollout" and dim in (0, 2) and np.any(oob_mask):
            raise ValueError(
                f"Rollout state dim '{name}' exceeded CartPole terminal bounds [{lo}, {hi}]: "
                f"min={float(np.min(col))}, max={float(np.max(col))}."
            )

    terminated_count = int(np.sum(dataset.terminated))
    return {
        "n_samples": n,
        "terminated_count": terminated_count,
        "terminated_rate_pct": float(100.0 * terminated_count / n),
        "action0_rate_pct": float(100.0 * np.mean(dataset.a == 0)),
        "out_of_bounds_pct": out_of_bounds_dims,
    }


def save_raw_dataset(
    dataset: RawTransitionDataset,
    npz_path: Path,
    sampling: SamplingMode,
    seed: int,
    bounds: tuple[tuple[float, float], ...] = CARTPOLE_AUDIT_BOUNDS,
    repo_root: Path | None = None,
    meta_dir: Path | None = None,
) -> RawDatasetFiles:
    """Validate and save raw continuous transitions as compressed .npz + .meta.json + .sha256."""
    sanity_stats = validate_raw_dataset(dataset=dataset, sampling=sampling, bounds=bounds)

    npz_path = Path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        s=dataset.s,
        a=dataset.a,
        r=dataset.r,
        s2=dataset.s2,
        terminated=dataset.terminated,
    )

    sha256 = compute_file_sha256(npz_path)
    target_meta_dir = Path(meta_dir) if meta_dir is not None else npz_path.parent
    target_meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = target_meta_dir / f"{npz_path.stem}.meta.json"
    sha256_path = target_meta_dir / f"{npz_path.stem}.sha256"

    metadata: dict[str, Any] = {
        "env_id": "CartPole-v1",
        "sampling": sampling,
        "seed": int(seed),
        "bounds": [list(b) for b in bounds],
        "n_samples": sanity_stats["n_samples"],
        "terminated_count": sanity_stats["terminated_count"],
        "terminated_rate_pct": sanity_stats["terminated_rate_pct"],
        "action0_rate_pct": sanity_stats["action0_rate_pct"],
        "out_of_bounds_pct": sanity_stats["out_of_bounds_pct"],
        "dtypes": {
            "s": str(dataset.s.dtype),
            "a": str(dataset.a.dtype),
            "r": str(dataset.r.dtype),
            "s2": str(dataset.s2.dtype),
            "terminated": str(dataset.terminated.dtype),
        },
        "gymnasium_version": gym.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "git_commit": get_git_commit_hash(cwd=repo_root),
        "file_name": npz_path.name,
        "file_size_bytes": int(npz_path.stat().st_size),
        "sha256": sha256,
    }

    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    sha256_path.write_text(f"{sha256}  {npz_path.name}\n", encoding="utf-8")
    return RawDatasetFiles(
        npz_path=npz_path,
        meta_path=meta_path,
        sha256_path=sha256_path,
        metadata=metadata,
    )


def load_raw_dataset(
    npz_path: Path,
    verify_sha256: bool = True,
    meta_dir: Path | None = None,
) -> tuple[RawTransitionDataset, dict[str, Any]]:
    """Load compressed raw dataset, verify SHA-256 checksum & sanity checks, and return (dataset, meta)."""
    npz_path = Path(npz_path)
    target_meta_dir = Path(meta_dir) if meta_dir is not None else npz_path.parent
    meta_path = target_meta_dir / f"{npz_path.stem}.meta.json"
    sha256_path = target_meta_dir / f"{npz_path.stem}.sha256"

    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    if verify_sha256:
        actual_sha = compute_file_sha256(npz_path)
        if sha256_path.exists():
            expected_sha = sha256_path.read_text(encoding="utf-8").strip().split()[0]
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {npz_path}: expected {expected_sha}, got {actual_sha}.")
        if "sha256" in metadata and actual_sha != metadata["sha256"]:
            raise ValueError(f"Metadata SHA-256 mismatch for {npz_path}.")

    with np.load(npz_path) as data:
        dataset = RawTransitionDataset(
            s=data["s"],
            a=data["a"],
            r=data["r"],
            s2=data["s2"],
            terminated=data["terminated"],
        )

    sampling: SamplingMode = metadata.get("sampling", "uniform")
    bounds = tuple(tuple(float(v) for v in b) for b in metadata.get("bounds", CARTPOLE_AUDIT_BOUNDS))
    validate_raw_dataset(dataset=dataset, sampling=sampling, bounds=bounds)
    return dataset, metadata


def build_empirical_model_audit(
    discretizer: StateDiscretizer,
    dataset: RawTransitionDataset,
    n_samples: int | None = None,
    pre_encoded: tuple[np.ndarray, np.ndarray] | None = None,
) -> EmpiricalModelAudit:
    """Estimate P_hat(s'|s,a) and R_hat(s,a) from the first n_samples transitions and compute Q1 diagnostics."""
    n = dataset.n_samples if n_samples is None else int(n_samples)
    if not (0 < n <= dataset.n_samples):
        raise ValueError(f"n_samples must be in (0, {dataset.n_samples}], got {n}.")

    total_states = discretizer.total_states
    n_nonterminal = discretizer.n_states
    term_id = discretizer.terminal_state

    if pre_encoded is not None:
        s_ids = pre_encoded[0][:n]
        s2_ids = pre_encoded[1][:n]
    else:
        s_ids = discretizer.encode_batch(dataset.s[:n])
        s2_ids = discretizer.encode_batch(dataset.s2[:n])
        s2_ids = np.where(dataset.terminated[:n], term_id, s2_ids)

    actions = dataset.a[:n]
    rewards = dataset.r[:n].astype(np.float64)

    n_actions = 2
    counts_list: list[sparse.csr_matrix] = []
    p_list: list[sparse.csr_matrix] = []
    r_list: list[np.ndarray] = []
    n_sa = np.zeros((n_nonterminal, n_actions), dtype=np.int32)
    visited_r_values: list[np.ndarray] = []

    for act in range(n_actions):
        mask = actions == act
        s_a = s_ids[mask]
        s2_a = s2_ids[mask]
        r_a = rewards[mask]

        ones = np.ones(s_a.shape[0], dtype=np.int32)
        c_mat = sparse.csr_matrix((ones, (s_a, s2_a)), shape=(total_states, total_states), dtype=np.int32)
        c_mat.sum_duplicates()

        row_counts = np.asarray(c_mat.sum(axis=1)).ravel()
        n_sa[:, act] = row_counts[:n_nonterminal].astype(np.int32)

        inv_counts = np.zeros(total_states, dtype=np.float64)
        visited_mask = row_counts > 0
        inv_counts[visited_mask] = 1.0 / row_counts[visited_mask]

        p_mat = (sparse.diags(inv_counts, format="csr") @ c_mat.astype(np.float64)).tocsr()
        r_sum = np.bincount(s_a, weights=r_a, minlength=total_states).astype(np.float64)
        r_vec = r_sum * inv_counts
        r_vec[term_id] = 0.0

        visited_nonterm = visited_mask[:n_nonterminal]
        if np.any(visited_nonterm):
            visited_r_values.append(r_vec[:n_nonterminal][visited_nonterm])

        counts_list.append(c_mat)
        p_list.append(p_mat)
        r_list.append(r_vec)

    total_pairs = n_actions * n_nonterminal
    lam = float(n) / float(total_pairs)
    visited_sa = int(np.count_nonzero(n_sa))
    coverage_pct = 100.0 * visited_sa / float(total_pairs)
    coverage_theory_pct = 100.0 * (1.0 - math.exp(-lam))
    coverage_ge10_pct = 100.0 * float(np.count_nonzero(n_sa >= 10)) / float(total_pairs)
    n_min = int(np.min(n_sa))
    n_median = float(np.median(n_sa))
    se_mean = 0.5 / math.sqrt(lam)
    se_worst = (0.5 / math.sqrt(n_min)) if n_min > 0 else None
    nnz = sum(int(c.nnz) for c in counts_list)

    all_r = np.concatenate(visited_r_values) if visited_r_values else np.array([0.0], dtype=np.float64)
    return EmpiricalModelAudit(
        discretizer=discretizer,
        counts=tuple(counts_list),
        P=tuple(p_list),
        R=tuple(r_list),
        n_sa=n_sa,
        n_samples=n,
        lam=lam,
        nnz=nnz,
        visited_sa=visited_sa,
        coverage_pct=coverage_pct,
        coverage_theory_pct=coverage_theory_pct,
        coverage_ge10_pct=coverage_ge10_pct,
        n_min=n_min,
        n_median=n_median,
        se_mean=se_mean,
        se_worst=se_worst,
        r_hat_min=float(np.min(all_r)),
        r_hat_mean=float(np.mean(all_r)),
        r_hat_max=float(np.max(all_r)),
    )


def evaluate_real_random_episodes(
    env_id: str = "CartPole-v1",
    num_episodes: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Run Random Policy on the real Gymnasium environment (seed + ep)."""
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")

    env = gym.make(env_id)
    env.action_space.seed(seed)
    lengths = np.zeros(num_episodes, dtype=np.float64)
    try:
        for ep in range(num_episodes):
            env.reset(seed=seed + ep)
            steps = 0
            while True:
                action = int(env.action_space.sample())
                _, _, terminated, truncated, _ = env.step(action)
                steps += 1
                if terminated or truncated:
                    break
            lengths[ep] = float(steps)
    finally:
        env.close()
    return lengths


def _build_csr_cdf(p_mat: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (indptr, indices, row_cdf) arrays from a CSR transition matrix for vectorized sampling."""
    p_csr = p_mat.tocsr()
    indptr = p_csr.indptr.astype(np.int64, copy=False)
    indices = p_csr.indices.astype(np.int64, copy=False)
    data = p_csr.data.astype(np.float64, copy=True)

    cdf = np.empty_like(data)
    for row in range(p_csr.shape[0]):
        start = indptr[row]
        end = indptr[row + 1]
        if start < end:
            np.cumsum(data[start:end], out=cdf[start:end])
            cdf[end - 1] = 1.0
    return indptr, indices, cdf


def simulate_random_episodes_in_model(
    discretizer: StateDiscretizer,
    P: tuple[sparse.csr_matrix, ...],
    num_episodes: int = 10_000,
    max_steps: int = 500,
    seed: int = 42,
    init_states_discrete: np.ndarray | None = None,
) -> ModelRolloutResult:
    """Simulate Random Policy purely inside P_hat until TERM / unseen / max_steps (no DP)."""
    if num_episodes <= 0:
        raise ValueError(f"num_episodes must be positive, got {num_episodes}.")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")

    rng = np.random.default_rng(seed)
    n_actions = len(P)
    term_id = discretizer.terminal_state
    cdfs = [_build_csr_cdf(p_mat) for p_mat in P]

    if init_states_discrete is not None:
        states = np.asarray(init_states_discrete, dtype=np.int64).copy()
        if states.shape != (num_episodes,):
            raise ValueError(f"init_states_discrete must have shape ({num_episodes},), got {states.shape}.")
    else:
        init_obs = rng.uniform(_CARTPOLE_INIT_LOW, _CARTPOLE_INIT_HIGH, size=(num_episodes, discretizer.ndim))
        states = discretizer.encode_batch(init_obs)

    lengths = np.zeros(num_episodes, dtype=np.float64)
    active_ep_ids = np.arange(num_episodes, dtype=np.int64)
    active_states = states

    term_stops = 0
    unseen_stops = 0

    for step in range(1, max_steps + 1):
        if active_ep_ids.size == 0:
            break

        actions = rng.integers(0, n_actions, size=active_ep_ids.size)
        u_vals = rng.random(size=active_ep_ids.size)
        next_states = np.full(active_ep_ids.size, -1, dtype=np.int64)

        for act in range(n_actions):
            act_mask = actions == act
            if not np.any(act_mask):
                continue
            indptr, indices, cdf = cdfs[act]
            s_sub = active_states[act_mask]
            u_sub = u_vals[act_mask]

            starts = indptr[s_sub]
            ends = indptr[s_sub + 1]
            has_trans = ends > starts

            sampled = np.full(s_sub.shape[0], -1, dtype=np.int64)
            if np.any(has_trans):
                lo = starts[has_trans].copy()
                hi = ends[has_trans] - 1
                u_valid = u_sub[has_trans]
                while np.any(lo < hi):
                    mid = (lo + hi) >> 1
                    go_right = u_valid > cdf[mid]
                    lo = np.where(go_right, mid + 1, lo)
                    hi = np.where(go_right, hi, mid)
                sampled[has_trans] = indices[lo]
            next_states[act_mask] = sampled

        unseen_mask = next_states == -1
        term_mask = next_states == term_id
        done_mask = unseen_mask | term_mask

        if np.any(done_mask):
            lengths[active_ep_ids[done_mask]] = float(step)
            unseen_stops += int(np.sum(unseen_mask))
            term_stops += int(np.sum(term_mask))

        keep_mask = ~done_mask
        active_ep_ids = active_ep_ids[keep_mask]
        active_states = next_states[keep_mask]

    max_step_stops = int(active_ep_ids.size)
    if max_step_stops > 0:
        lengths[active_ep_ids] = float(max_steps)

    return ModelRolloutResult(
        num_episodes=num_episodes,
        lengths=lengths,
        term_stops=term_stops,
        unseen_stops=unseen_stops,
        max_step_stops=max_step_stops,
    )


def compare_length_distributions(
    real_lengths: np.ndarray,
    model_lengths: np.ndarray,
) -> dict[str, float]:
    """Compute distribution statistics and two-sample distances (KS, Wasserstein-1) between Real and Model."""
    r_arr = np.asarray(real_lengths, dtype=np.float64)
    m_arr = np.asarray(model_lengths, dtype=np.float64)

    ks_res = stats.ks_2samp(r_arr, m_arr)
    w1_dist = float(stats.wasserstein_distance(r_arr, m_arr))

    real_mean = float(np.mean(r_arr))
    real_std = float(np.std(r_arr))
    model_mean = float(np.mean(m_arr))
    model_std = float(np.std(m_arr))

    return {
        "real_n": float(r_arr.size),
        "real_mean": real_mean,
        "real_std": real_std,
        "real_se": float(real_std / math.sqrt(r_arr.size)),
        "real_median": float(np.median(r_arr)),
        "real_min": float(np.min(r_arr)),
        "real_max": float(np.max(r_arr)),
        "model_n": float(m_arr.size),
        "model_mean": model_mean,
        "model_std": model_std,
        "model_se": float(model_std / math.sqrt(m_arr.size)),
        "model_median": float(np.median(m_arr)),
        "model_min": float(np.min(m_arr)),
        "model_max": float(np.max(m_arr)),
        "mean_diff": float(model_mean - real_mean),
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "wasserstein_dist": w1_dist,
    }


def save_nb_audit_artifacts(
    audit: EmpiricalModelAudit,
    metrics_payload: dict[str, Any],
    nb_dir: Path,
) -> dict[str, Path]:
    """Save per-NB artifacts: counts_a0.npz, counts_a1.npz, n_sa.npz (gitignored) and metrics.json."""
    nb_dir = Path(nb_dir)
    nb_dir.mkdir(parents=True, exist_ok=True)

    counts_a0_path = nb_dir / "counts_a0.npz"
    counts_a1_path = nb_dir / "counts_a1.npz"
    n_sa_path = nb_dir / "n_sa.npz"
    metrics_path = nb_dir / "metrics.json"

    sparse.save_npz(counts_a0_path, audit.counts[0], compressed=True)
    sparse.save_npz(counts_a1_path, audit.counts[1], compressed=True)
    np.savez_compressed(n_sa_path, n_sa=audit.n_sa)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return {
        "counts_a0": counts_a0_path,
        "counts_a1": counts_a1_path,
        "n_sa": n_sa_path,
        "metrics": metrics_path,
    }
