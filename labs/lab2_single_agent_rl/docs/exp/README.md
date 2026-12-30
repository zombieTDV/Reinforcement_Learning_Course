# lab2_single_agent_rl — Unified Experiment Hub (`docs/exp/`)

- **Motivation/Background**: Colocates every experiment report, plot, and lightweight result inside a single self-contained folder under `labs/lab2_single_agent_rl/docs/exp/<exp_name>/`.
- **Purpose**: Provide a single index of all experiments in `lab2_single_agent_rl`.
- **Overview Pipeline**: Script (`labs/lab2_single_agent_rl/src/`) → local run state (`runs/`, `checkpoints/`, gitignored) → committed summary (`README.md`, `plots/`, `results/`).
- **Detailed Plan**: Copy `example/` or [agents/templates/EXPERIMENT_TEMPLATE.md](../../../../agents/templates/EXPERIMENT_TEMPLATE.md) for each new experiment.
- **References**: [Lab README](../../README.md), [agents/templates/EXPERIMENT_TEMPLATE.md](../../../../agents/templates/EXPERIMENT_TEMPLATE.md).
- **Created**: 2026-12-30T09:55:00+07:00
- **Last Updated**: 2026-12-30T09:55:00+07:00

---

## Experiment Index

| Experiment | Summary | Status |
| :--- | :--- | :--- |
| [lab2_td_control/](lab2_td_control/) | Lab 2 Q-learning vs SARSA benchmarks (EXP 1–5 plots & summary) | Completed |
| [example/](example/) | Reference folder skeleton for unified experiment tracking | Template |
