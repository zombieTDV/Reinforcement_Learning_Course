"""Lab 1 experiment settings and YAML loading."""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

LAB_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = LAB_ROOT / "configs" / "config_lab1.yaml"
DEFAULT_ROOT = LAB_ROOT / "experiments" / "lab1_foundations"


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    baseline_episodes: int = 100
    evaluation_episodes: int = 100
    model_collection_episodes: int = 2_000
    model_validation_episodes: int = 100
    bins_per_dimension: int = 10
    gamma: float = 0.99
    tolerance: float = 1e-5
    max_vi_sweeps: int = 2_000
    max_pi_iterations: int = 100
    max_policy_evaluation_sweeps: int = 2_000
    moving_average_window: int = 10

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name not in {"gamma", "tolerance"} and type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2^32)")
        if not 2 <= self.bins_per_dimension <= 32:
            raise ValueError("bins_per_dimension must be in [2, 32]")
        if not 0 <= self.gamma < 1 or not 0 < self.tolerance < float("inf"):
            raise ValueError("Expected 0 <= gamma < 1 and finite positive tolerance")
        for field in fields(self):
            if field.name.endswith("episodes") and not 1 <= getattr(self, field.name) <= 100_000:
                raise ValueError(f"{field.name} must be in [1, 100000]")
        for name in ("max_vi_sweeps", "max_pi_iterations", "max_policy_evaluation_sweeps",
                     "moving_average_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")

    def seed_for(self, phase):
        offsets = {"sample": 100_000, "validation": 200_000, "cartpole": 300_000,
                   "mountaincar": 400_000}
        return self.seed + offsets[phase]


def load_settings(path: Path, **overrides):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Lab config must be a YAML mapping")
    return replace(Settings(**data), **{key: value for key, value in overrides.items()
                                       if value is not None})
