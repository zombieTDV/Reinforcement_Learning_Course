"""Chạy Lab 1 từ đầu tới cuối. Mỗi bước in công thức trước, rồi mới tính.

    python -m labs.lab1_rl_foundations.src.main
    python -m labs.lab1_rl_foundations.src.main --samples 20000 --bins 6    # chạy thử nhanh
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import yaml

from labs.lab1_rl_foundations.src import plots
from labs.lab1_rl_foundations.src.agents import (
    PolicyAgent,
    RandomAgent,
    describe_environment,
    play_episodes,
)
from labs.lab1_rl_foundations.src.discretizer import StateDiscretizer
from labs.lab1_rl_foundations.src.dynamic_programming import PolicyIteration, Solution, ValueIteration
from labs.lab1_rl_foundations.src.empirical_model import EmpiricalModel, TransitionSampler
from labs.lab1_rl_foundations.src.mdp import MDP

LAB_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = LAB_ROOT / "configs" / "config_lab1_csr.yaml"
OUTPUT_ROOT = LAB_ROOT / "docs" / "exp" / "lab1_core"


def show(title: str, *formulas: str) -> None:
    print(f"\n=== {title} ===")
    for formula in formulas:
        print(f"    {formula}")


def summarize(returns: np.ndarray) -> dict[str, float]:
    return {"mean": float(returns.mean()), "std": float(returns.std()), "episodes": len(returns)}


class Lab1Pipeline:
    """Nối các bước: mẫu -> P̂, R̂ -> V, Q -> π* -> chơi thật."""

    def __init__(self, config: dict, bins: int, samples: int, output: Path) -> None:
        self.seed = config["seed"]
        self.random_config = config["phase1"]
        self.model_config = config["phase2"]
        self.dp_config = config["phase3"]
        self.samples = samples
        self.output = output
        self.discretizer = StateDiscretizer(bins, self.model_config["bounds"])

    def run(self) -> dict:
        random_summary = self.run_random_agent()
        mdp, model_summary = self.build_mdp()
        solutions, dp_summary = self.solve(mdp)
        summary = {
            "seed": self.seed,
            "bins": self.discretizer.bins,
            "samples": self.samples,
            "random_agent": random_summary,
            "model": model_summary,
            "dp": dp_summary,
            "evaluation": self.evaluate(solutions),
        }
        path = self.output / "results" / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu {path} và các hình trong {self.output / 'plots'}")
        return summary

    def run_random_agent(self) -> dict:
        show("Mục 2-3: môi trường và Random Agent", "a ~ Uniform(A)", "G = Σ_t r_t")
        summary = {}
        for env_id in self.random_config["environments"]:
            with gym.make(env_id) as env:
                for key, value in describe_environment(env).items():
                    print(f"{env_id:15} {key:12}: {value}")
                agent = RandomAgent(env.action_space, self.seed)
                returns = play_episodes(env, agent, self.random_config["episodes"], self.seed)
            summary[env_id] = summarize(returns)
            print(f"{env_id:15} {'Random':12}: {returns.mean():.2f} ± {returns.std():.2f}")
            path = self.output / "plots" / f"{env_id.lower()}_random.png"
            plots.plot_learning_curve(
                returns, f"{env_id}: Random Agent", path, self.random_config["moving_average_window"]
            )
        return summary

    def build_mdp(self) -> tuple[MDP, dict]:
        gamma = self.dp_config["gamma"]
        show("Mục 4.1: MDP", "MDP = (S, A, P, R, γ)", f"A = {{0: trái, 1: phải}},  γ = {gamma}")
        show("Mục 4.2: rời rạc hóa", "s = b_0·B³ + b_1·B² + b_2·B + b_3", "|S| = B⁴ + 1")
        print(f"B = {self.discretizer.bins}  ->  |S| = {self.discretizer.n_states:,}")

        show("Mục 4.3: ước lượng từ mẫu", "P̂(s'|s,a) = N(s,a,s') / N(s,a)", "R̂(s,a) = Σr / N(s,a)")
        data = TransitionSampler(self.discretizer.bounds).sample(self.samples, self.seed)
        model = EmpiricalModel(self.discretizer)
        mdp = model.fit(data, gamma)
        print(f"{self.samples:,} mẫu, phủ {model.coverage:.2%} cặp (s,a), N(s,a) nhỏ nhất = {model.N_sa.min()}")
        return mdp, {"n_states": mdp.n_states, "coverage": model.coverage, "min_N_sa": int(model.N_sa.min())}

    def solve(self, mdp: MDP) -> tuple[dict[str, Solution], dict]:
        show(
            "Mục 4.4: Dynamic Programming",
            "Q(s,a) = R(s,a) + γ Σ_s' P(s'|s,a) V(s')",
            "VI: V(s) <- max_a Q(s,a)",
            "PI: tính V của π, rồi π(s) <- argmax_a Q(s,a)",
        )
        eps, eps_eval = self.dp_config["eps"], self.dp_config["eps_eval"]
        solvers = {
            "VI": ValueIteration(mdp, eps),
            "PI (lặp)": PolicyIteration(mdp, eps_eval, "iterative"),
            "PI (giải hệ)": PolicyIteration(mdp, eps_eval, "exact"),
        }
        solutions, summary = {}, {}
        for name, solver in solvers.items():
            start = time.perf_counter()
            solution = solver.solve()
            seconds = time.perf_counter() - start
            if not solution.converged:
                raise RuntimeError(f"{name} chưa hội tụ.")
            solutions[name] = solution
            summary[name] = {
                "iterations": solution.iterations,
                "v_updates": len(solution.deltas),
                "seconds": seconds,
            }
            print(f"{name:13}: {solution.iterations:4} vòng, {len(solution.deltas):5} lần cập nhật V, {seconds:.2f}s")
        plots.plot_convergence(solutions, self.output / "plots" / "dp_convergence.png")

        if self.discretizer.bins == 10:
            left, right = solutions["VI"].Q[5595]
            action = ("trái", "phải")[solutions["VI"].policy[5595]]
            print(f"Ví dụ ô 5595 = {self.discretizer.decode(5595)}: Q(trái) = {left:.2f}, Q(phải) = {right:.2f} -> đẩy {action}")
        return solutions, summary

    def evaluate(self, solutions: dict[str, Solution]) -> dict:
        show("Mục 4.5: chơi trên CartPole thật", "a = π*(s)", "mean = (1/n) Σ_i G_i")
        episodes = self.dp_config["eval_episodes"]
        with gym.make("CartPole-v1") as env:
            agents = {"Random": RandomAgent(env.action_space, self.seed)}
            agents |= {name: PolicyAgent(self.discretizer, sol.policy) for name, sol in solutions.items()}
            returns = {name: play_episodes(env, agent, episodes, self.seed) for name, agent in agents.items()}
        for name, values in returns.items():
            print(f"{name:13}: {values.mean():6.2f} ± {values.std():.2f}  ({episodes} ván)")
        plots.plot_comparison(returns, self.output / "plots" / "dp_vs_random.png")
        return {name: summarize(values) for name, values in returns.items()}


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # để Windows in được γ, Σ, π
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Chạy toàn bộ Lab 1.")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--samples", type=int, default=config["phase2"]["n_samples"])
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    Lab1Pipeline(config, args.bins, args.samples, args.output).run()


if __name__ == "__main__":
    main()
