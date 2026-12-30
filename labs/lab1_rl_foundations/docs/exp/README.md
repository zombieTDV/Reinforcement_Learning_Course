# lab1_rl_foundations — Unified Experiment Hub (`docs/exp/`)

- **Motivation/Background**: Colocates every experiment report, plot, and lightweight result inside a single self-contained folder under `labs/lab1_rl_foundations/docs/exp/<exp_name>/`.
- **Purpose**: Provide a single index of all experiments in `lab1_rl_foundations`.
- **Overview Pipeline**: Script (`labs/lab1_rl_foundations/src/`) → local run state (`runs/`, `checkpoints/`, gitignored) → committed summary (`README.md`, `plots/`, `results/`).
- **Detailed Plan**: Copy `example/` or [agents/templates/EXPERIMENT_TEMPLATE.md](../../../../agents/templates/EXPERIMENT_TEMPLATE.md) for each new experiment.
- **References**: [Lab README](../../README.md), [agents/templates/EXPERIMENT_TEMPLATE.md](../../../../agents/templates/EXPERIMENT_TEMPLATE.md).
- **Created**: 2026-12-30T09:55:00+07:00
- **Last Updated**: 2026-12-30T09:55:00+07:00

---

## Experiment Index

| Experiment | Summary | Status |
| :--- | :--- | :--- |
| [lab1_core/](lab1_core/) | Core Lab 1 end-to-end DP & random baseline pipeline outputs | Active |
| [lab1_foundations/](lab1_foundations/) | Parallel 3-seed discretization & sample-budget study | Active |
| [random_baseline/](random_baseline/) | Phase 1 random baseline rewards, HUD demos & videos | Completed |
| [phase2_model_audit/](phase2_model_audit/) | Phase 2 empirical MDP audit (coverage, transition distributions) | Completed |
| [phase3_dp/](phase3_dp/) | Phase 3 Value Iteration & Policy Iteration benchmarks + videos | Completed |
| [example/](example/) | Reference folder skeleton for unified experiment tracking | Template |
