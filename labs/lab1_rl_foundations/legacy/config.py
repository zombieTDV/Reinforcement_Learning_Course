"""Lab 1 unified experiment settings and YAML loading across Phases 1-3."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

LAB_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = LAB_ROOT / "configs" / "config_lab1.yaml"
CSR_CONFIG_PATH = LAB_ROOT / "configs" / "config_lab1_csr.yaml"
DEFAULT_ROOT = LAB_ROOT / "docs" / "exp" / "lab1_foundations"

DEFAULT_SEEDS: tuple[int, ...] = (42, 10_042, 20_042)
DEFAULT_BIN_SWEEP: tuple[int, ...] = (6, 8, 10, 12, 14, 18)
DEFAULT_BUDGET_SWEEP: tuple[int, ...] = (250, 500, 1_000, 2_000, 4_000, 8_000)
DEFAULT_DISCRETIZATION_LOW: tuple[float, ...] = (-4.8, -4.0, -0.41888, -4.0)
DEFAULT_DISCRETIZATION_HIGH: tuple[float, ...] = (4.8, 4.0, 0.41888, 4.0)

PHASE_SEED_OFFSETS: dict[str, int] = {
    "sample": 100_000,
    "validation": 200_000,
    "cartpole": 300_000,
    "mountaincar": 400_000,
}

ENV_TO_PHASE: dict[str, str] = {
    "CartPole-v1": "cartpole",
    "MountainCar-v0": "mountaincar",
}

_INT_FIELDS = {
    "seed",
    "baseline_episodes",
    "evaluation_episodes",
    "model_collection_episodes",
    "model_validation_episodes",
    "bins_per_dimension",
    "max_vi_sweeps",
    "max_pi_iterations",
    "max_policy_evaluation_sweeps",
    "moving_average_window",
}
_INT_TUPLE_FIELDS = {"seeds", "bin_sweep", "budget_sweep"}
_FLOAT_TUPLE_FIELDS = {"discretization_low", "discretization_high"}


def _validate_int_sequence(name: str, values: tuple[int, ...], low: int, high: int) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError(f"{name} must be a non-empty sequence of integers")
    if any(type(v) is not int or not low <= v <= high for v in values):
        raise ValueError(f"{name} values must be integers in [{low}, {high}]")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} values must be distinct")


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    baseline_episodes: int = 100
    evaluation_episodes: int = 100
    model_collection_episodes: int = 2_000
    model_validation_episodes: int = 100
    bins_per_dimension: int = 10
    bin_sweep: tuple[int, ...] = DEFAULT_BIN_SWEEP
    budget_sweep: tuple[int, ...] = DEFAULT_BUDGET_SWEEP
    discretization_low: tuple[float, ...] = DEFAULT_DISCRETIZATION_LOW
    discretization_high: tuple[float, ...] = DEFAULT_DISCRETIZATION_HIGH
    gamma: float = 0.99
    tolerance: float = 1e-5
    max_vi_sweeps: int = 2_000
    max_pi_iterations: int = 100
    max_policy_evaluation_sweeps: int = 2_000
    moving_average_window: int = 10

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in _INT_FIELDS and type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2^32)")
        _validate_int_sequence("seeds", self.seeds, 0, 2**32 - 1)
        if not 2 <= self.bins_per_dimension <= 32:
            raise ValueError("bins_per_dimension must be in [2, 32]")
        _validate_int_sequence("bin_sweep", self.bin_sweep, 2, 32)
        _validate_int_sequence("budget_sweep", self.budget_sweep, 1, 100_000)
        if (
            not isinstance(self.discretization_low, tuple)
            or not isinstance(self.discretization_high, tuple)
            or len(self.discretization_low) != 4
            or len(self.discretization_high) != 4
        ):
            raise ValueError("discretization_low and discretization_high must be 4-tuples")
        if any(
            type(lo) not in (int, float)
            or type(hi) not in (int, float)
            or not lo < hi
            for lo, hi in zip(self.discretization_low, self.discretization_high, strict=True)
        ):
            raise ValueError("Each discretization bound must satisfy finite low < high")
        if not 0 <= self.gamma < 1 or not 0 < self.tolerance < float("inf"):
            raise ValueError("Expected 0 <= gamma < 1 and finite positive tolerance")
        for field in fields(self):
            if field.name.endswith("episodes") and not 1 <= getattr(self, field.name) <= 100_000:
                raise ValueError(f"{field.name} must be in [1, 100000]")
        for name in ("max_vi_sweeps", "max_pi_iterations", "max_policy_evaluation_sweeps",
                     "moving_average_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")

    def seed_for(self, phase: str, base_seed: int | None = None) -> int:
        root_seed = self.seed if base_seed is None else base_seed
        return root_seed + PHASE_SEED_OFFSETS[phase]

    def seed_for_env(self, env_name: str, base_seed: int | None = None) -> int:
        return self.seed_for(ENV_TO_PHASE[env_name], base_seed=base_seed)


def _normalize_value(key: str, value):
    if key in _INT_TUPLE_FIELDS and isinstance(value, (list, tuple)):
        return tuple(value)
    if key in _FLOAT_TUPLE_FIELDS and isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    return value


def load_settings(path: Path = CONFIG_PATH, **overrides) -> Settings:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Lab config must be a YAML mapping")
    normalized = {key: _normalize_value(key, value) for key, value in data.items()}
    clean_overrides = {
        key: _normalize_value(key, value)
        for key, value in overrides.items()
        if value is not None
    }
    return replace(Settings(**normalized), **clean_overrides)


def load_csr_config(path: Path = CSR_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the unified Phase 1–3 CSR configuration YAML (synced with FINAL_REPORT)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Lab 1 CSR config must be a YAML mapping")
    for section in ("phase1", "phase2", "phase3"):
        if not isinstance(data.get(section), dict):
            raise ValueError(f"Missing required config section: {section!r}")

    seed = int(data["seed"])
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2^32), got {seed}")

    p2 = data["phase2"]
    sampling = str(p2["sampling"])
    if sampling not in ("uniform", "rollout"):
        raise ValueError(f"phase2.sampling must be 'uniform' or 'rollout', got {sampling!r}")
    raw_bounds = p2["bounds"]
    if not isinstance(raw_bounds, list) or len(raw_bounds) != 4:
        raise ValueError("phase2.bounds must be a list of 4 [low, high] pairs")
    bounds = tuple((float(lo), float(hi)) for lo, hi in raw_bounds)
    if any(not lo < hi for lo, hi in bounds):
        raise ValueError(f"Each bound in phase2.bounds must satisfy low < high, got {bounds}")

    p3 = data["phase3"]
    gamma = float(p3["gamma"])
    eps = float(p3["eps"])
    eps_eval = float(p3["eps_eval"])
    if not 0.0 <= gamma < 1.0 or not eps > 0.0 or not eps_eval > 0.0:
        raise ValueError("phase3 requires 0 <= gamma < 1 and positive eps/eps_eval")

    return {
        "seed": seed,
        "phase1": {
            "environments": tuple(str(e) for e in data["phase1"]["environments"]),
            "episodes": int(data["phase1"]["episodes"]),
            "moving_average_window": int(data["phase1"]["moving_average_window"]),
        },
        "phase2": {
            "environment": str(p2["environment"]),
            "sampling": sampling,
            "n_samples": int(p2["n_samples"]),
            "n_grid": tuple(int(n) for n in p2["n_grid"]),
            "bins": tuple(int(b) for b in p2["bins"]),
            "bounds": bounds,
            "real_episodes": int(p2["real_episodes"]),
            "model_episodes": int(p2["model_episodes"]),
        },
        "phase3": {
            "environment": str(p3["environment"]),
            "bins": tuple(int(b) for b in p3["bins"]),
            "gamma": gamma,
            "eps": eps,
            "eps_eval": eps_eval,
            "toy_gamma": float(p3.get("toy_gamma", 0.9)),
            "toy_eps": float(p3.get("toy_eps", 1e-6)),
            "runs": int(p3["runs"]),
            "eval_episodes": int(p3["eval_episodes"]),
            "random_episodes": int(p3["random_episodes"]),
            "worker_timeout": int(p3["worker_timeout"]),
        },
    }
