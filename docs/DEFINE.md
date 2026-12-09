# Project Definition (`DEFINE.md`) — Reinforcement Learning Course

| Field | Value |
| :--- | :--- |
| **Document Type** | Project Definition & Requirements Contract |
| **Status** | Active Specification (Pre-Code Gate 1) |
| **Owner** | RL Team (Vuong, Manh, Uyen, Tuan, Huy, Thanh, Nhat) |
| **Scope** | Global Course Repository (4 Multi-Track Labs) |
| **Created** | 2026-12-09T16:30:00+07:00 |
| **Last Updated** | 2026-12-09T16:30:00+07:00 |
| **Reference** | [docs/README.md](README.md), [docs/DESIGN.md](DESIGN.md), [docs/assignments/](assignments/) |

---

> [!IMPORTANT]
> **Understand Before Coding (No Vibe Coding):** Before writing implementation code for any lab module, review that lab's track spec (`labs/lab*/README.md`) and update any lab-specific design details in `docs/DESIGN.md`. Always build and verify a working **MVP** for each lab before running hyperparameter sweeps or ablations.

---

## 1. Project Name & Summary

- **Project Name:** `Reinforcement_Learning_Course`
- **Course Instructor:** PhD Nguyễn Thị Khánh Tiên (`tienntk@ut.edu.vn`)
- **Team Members (7):** Vuong, Manh, Uyen, Tuan, Huy, Thanh, Nhat
- **Domain / Track:** Reinforcement Learning (MDP/DP → Tabular TD Control → Value-Based & Function Approximation → Deep Q-Networks)
- **One-Line Summary:** A modular, reproducible Multi-Track Python/PyTorch codebase implementing Labs 1–4 of the Reinforcement Learning course using Gymnasium, full experiment tracking, automated tests, and 5W1H empirical analysis.

---

## 2. Problem Statement & Assignment Briefs

- **Problem Statement:** Implement, compare, and deeply analyze core Reinforcement Learning algorithms across discrete and continuous-state Gymnasium environments—progressing from random baselines and model-based Dynamic Programming (Lab 1), to tabular off-policy Q-Learning and on-policy SARSA (Lab 2), TD(0), n-step Q-Learning, and neural Q-approximation (Lab 3), and stabilized Deep Q-Networks with Experience Replay and Target Networks (Lab 4).
- **Source Briefs (Archived Verbatim):**
  - [Lab 1 PDF](assignments/Lab1.pdf) — *Nền tảng Reinforcement Learning*
  - [Lab 2 PDF](assignments/Lab2.pdf) — *Thực hành Chương 2: Single-Agent RL (Q-learning & SARSA)*
  - [Lab 3 PDF](assignments/Lab3.pdf) — *Thực hành Chương 3: Value-Based RL (TD(0), n-step Q-learning, Neural Q-Approx)*
  - [Lab 4 PDF](assignments/Lab4.pdf) — *Thực hành Chương 4: Deep Q-Network (DQN)*

---

## 3. Target Users & Stakeholders

- **Primary Users:** The 7 student contributors collaborating in parallel across Labs 1–4 without merge conflicts or cross-lab tangling.
- **Evaluators / Audience:** Course instructor (PhD Nguyễn Thị Khánh Tiên) and lab graders.
- **Required Deliverables:**
  - Modular, self-contained runnable Python scripts per lab (`labs/lab*/src/`).
  - Reproducible learning curves, loss curves, and comparison plots (`labs/lab*/experiments/<exp>/plots/`).
  - 5W1H metrics and written answers to all lab theory/analysis questions.
  - Per-contributor AI usage logs (`docs/AI-Human-logs/<member>.md`).

---

## 4. Input / Output Specification

| Direction | Name | Format / Schema | Source / Destination | Example |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | Gymnasium Env Observations & Lab Configs | Env state arrays (`Box` / `Discrete`), YAML configs | `gymnasium.make(...)`, `labs/lab*/configs/*.yaml` | `CartPole-v1` (4D float), `FrozenLake-v1` (int 0..15) |
| **Output** | Trained Policies, Checkpoints, Logs, Plots, Metrics | `.pt` checkpoints, `.jsonl` episode histories, `.json` 5W1H summaries, `.png` plots | `labs/lab*/experiments/<exp>/` | Mean eval reward, win rate curves, loss plots |

---

## 5. Core Features (MVP First per Lab)

### MVP Scope (Build & Verify First per Lab)
1. **Lab 1 MVP:** Env inspector + Random Agent (`>=100` episodes) on `CartPole-v1` & `MountainCar-v0` + discretized MDP Value Iteration & Policy Iteration.
2. **Lab 2 MVP:** Tabular Q-Learning + SARSA on `FrozenLake-v1` (`is_slippery=True`) with combined win-rate learning curve.
3. **Lab 3 MVP:** Discretized `TD(0)` vs. MC on `CartPole-v1`, `n-step Q-learning` (`n=1,3,5`), and minimal PyTorch `Q_\theta` MLP.
4. **Lab 4 MVP:** Modular PyTorch DQN on `CartPole-v1` with Experience Replay and periodic Target Network sync.

### Post-MVP / Ablation & Polish Scope
1. Fine-grained bin sweeps (Lab 1), $\epsilon$-decay sweeps (Lab 2), `n`-step buffer edge-case benchmarks (Lab 3).
2. Full Lab 4 ablations (disable Replay, disable Target Network, sweep `lr`, `epsilon_decay`, `batch_size`; `LunarLander-v3` once Box2D is installed; evaluate/document `BipedalWalker-v3` continuous-action constraint).

---

## 6. Technical Constraints

- **Platform & Runtime:** Windows / Linux Python `>=3.11, <3.13`, `gymnasium>=1.0.0`, `torch>=2.2.0`, `numpy`, `matplotlib`.
- **Compute:** Labs 1–4 MLPs must run cleanly on CPU for fast CI/smoke tests, with CUDA acceleration optional when GPU is available.
- **Engineering Rules:**
  - Modular, self-contained code per lab (`labs/lab*/src/`); no cross-lab imports or monolithic tangling.
  - Script-only training loops with deterministic seeding and saved configs/logs; notebooks (`notebooks/`) are strictly for analysis & plotting.
  - Reproducible experiment isolation under `labs/<lab>/experiments/<experiment>/`.

---

## 7. Evaluation Criteria & Success Metrics

| Lab | Primary Criterion | Baseline Comparison | Verification Command |
| :--- | :--- | :--- | :--- |
| **Lab 1** | DP policy outperforms Random Agent on CartPole; all questions answered | Random Agent (`>=100` eps) | `pytest labs/lab1_rl_foundations/tests -q` |
| **Lab 2** | Q-Learning & SARSA learn winning policies on `FrozenLake-v1`; `is_slippery=True` safety compared | Q-Learning vs. SARSA vs. Random | `pytest labs/lab2_single_agent_rl/tests -q` |
| **Lab 3** | `TD(0)` vs. MC error plot, `n=1,3,5` curves, PyTorch `Q_\theta` loss & reward plots | MC / TD(0) / Tabular Q | `pytest labs/lab3_value_based_rl/tests -q` |
| **Lab 4** | DQN solves `CartPole-v1` stably + Replay/Target Net ablations & sweeps completed | Random Agent & Tabular Q | `pytest labs/lab4_dqn/tests -q` |

---

## 8. Explicit Non-Goals (Out of Scope)

- Policy Gradient / Actor-Critic methods (PPO, SAC, A2C) except if explicitly used as a note when contrasting continuous control (`BipedalWalker-v3`) in Lab 4.
- Distributed multi-node training or training directly inside Jupyter notebook loops.

---

## 9. Locked Objective

```text
Deliver modular, self-contained, and fully reproducible Gymnasium + PyTorch implementations for Labs 1–4 in parallel across the 7-person team, meeting every empirical plot, ablation, and theory requirement with verified tests and transparent per-member AI usage logs.
```
