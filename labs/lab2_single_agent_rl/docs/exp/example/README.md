# example — Example Experiment Report

- **Motivation/Background**: Demonstrates the unified self-contained experiment layout under `labs/lab2_single_agent_rl/docs/exp/<exp_name>/`.
- **Purpose**: Minimal skeleton containing `README.md`, `plots/`, and `results/`.
- **Overview Pipeline**: Run script → local `runs/`/`checkpoints/` (gitignored) → commit `README.md`, `plots/`, `results/`.
- **Detailed Plan**: Copy this folder for new experiments in `lab2_single_agent_rl`.
- **References**: [Experiment Index](../README.md), [results/README.md](results/README.md).
- **Created**: 2026-12-30T09:55:00+07:00
- **Last Updated**: 2026-12-30T09:55:00+07:00

---

Heavy or regenerable outputs (`runs/`, `checkpoints/`, `tb_logs/`, `*.pt`, `*.pth`, `*.safetensors`, `*.npz`, `*.db`, `*.sqlite`) stay gitignored under `**/docs/exp/**`.
