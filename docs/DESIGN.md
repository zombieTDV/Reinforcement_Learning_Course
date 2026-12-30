# System Design & Architecture (`DESIGN.md`) — Reinforcement Learning Course

| Field | Value |
| :--- | :--- |
| **Document Type** | System Design, Multi-Track Architecture & Milestone Roadmap |
| **Status** | Active Design (Pre-Code Gate 2) |
| **Owner** | RL Team (Vuong, Manh, Uyen, Tuan, Huy, Thanh, Nhat) |
| **Scope** | Global Course Repository (Archetype B: Multi-Track) |
| **Created** | 2026-12-09T16:30:00+07:00 |
| **Last Updated** | 2026-12-10T23:32:00+07:00 |
| **Reference** | [docs/DEFINE.md](DEFINE.md), [docs/README.md](README.md), [agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) |

---

> [!IMPORTANT]
> This repository follows **Archetype B: Multi-Track / Feature-Modular Layout** so the 7 team members can develop Labs 1–4 independently without cross-module tangling.

---

## 1. System Architecture

```mermaid
flowchart TB
    ROOT["Global Core (agents/, docs/, src/utils/, tests/)"]
    L1["labs/lab1_rl_foundations/\n(Random, Discretized MDP, VI/PI)"]
    L2["labs/lab2_single_agent_rl/\n(Q-Learning, SARSA on FrozenLake)"]
    L3["labs/lab3_value_based_rl/\n(TD(0), n-step Q, PyTorch Q-Approx)"]
    L4["labs/lab4_dqn/\n(DQN, Replay Buffer, Target Net, Ablations)"]

    ROOT -->|"shared logging, seeding, rules"| L1
    ROOT -->|"shared logging, seeding, rules"| L2
    ROOT -->|"shared logging, seeding, rules"| L3
    ROOT -->|"shared logging, seeding, rules"| L4
```

- **Isolation Rule:** Each lab (`labs/lab*`) owns its own `src/`, `tests/`, `configs/`, `notebooks/`, and `docs/` (including `docs/exp/<experiment>/`). Lab tracks never import internal modules from other lab tracks directly; any truly shared utility (seeding, plotting style, episode logger) lives in root `src/utils/`.

---

## 2. Modules & Responsibilities

| Module / Track | Path | Responsibility |
| :--- | :--- | :--- |
| Root Shared Utilities | `src/utils/` | Shared deterministic seeding, run logger, plotting helpers (zero lab-specific coupling) |
| Lab 1 Track | `labs/lab1_rl_foundations/` | Env inspection (`CartPole-v1`, `MountainCar-v0`), Random Agent, discretized MDP $\hat{P}/\hat{R}$, Value/Policy Iteration |
| Lab 2 Track | `labs/lab2_single_agent_rl/` | `FrozenLake-v1` tabular Q-Learning & SARSA, $\epsilon$-greedy decay, `is_slippery=True` safety comparison |
| Lab 3 Track | `labs/lab3_value_based_rl/` | `CartPole-v1` `TD(0)` vs. MC prediction, `n-step Q-learning` (`n=1,3,5`), PyTorch MLP Q-approx + simple replay |
| Lab 4 Track | `labs/lab4_dqn/` | PyTorch Q-network, Experience Replay, Target Network, full ablations & sweeps (`CartPole-v1`, `LunarLander-v3`) |

---

## 3. Folder Structure

- **Chosen Archetype:** **Multi-Track / Feature-Modular** ([agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md)).
- **Per-Lab Substructure:** Every `labs/<lab_name>/` mirrors the self-contained layout:
  ```text
  labs/<lab_name>/
  ├── README.md                  # Lab objectives, exercises, & analysis questions
  ├── src/                       # Modular Python scripts & agents
  ├── tests/                     # Unit & smoke tests for this lab
  ├── configs/                   # YAML hyperparameter configs
  ├── notebooks/                 # Analysis & report plotting notebooks ONLY
  ├── docs/                      # Lab-scoped phase specs, trackers, unified exp/, & bugs
  │   ├── phases/
  │   ├── progress/
  │   ├── exp/                   # Unified: <exp>/{README.md, plots/, results/} (runs/ gitignored)
  │   │   └── <experiment>/      # e.g. example/ (checkpoints/ & runs/ stay local/gitignored)
  │   └── bugs/
  ```

---

## 4. Data Flow

1. **Config & Env Initialization:** Lab CLI loads YAML/CLI hyperparameters, calls `set_seed(seed)`, and constructs the Gymnasium environment.
2. **Interaction Loop (MVP Script):** Agent selects actions (`random`, $\epsilon$-greedy, greedy) and collects transitions $(s, a, r, s', \text{done})$ inside a CLI runner script under `labs/<lab>/src/`.
3. **Learning / Update Step:** Tabular updates ($V$, $Q$, VI/PI) or PyTorch mini-batch TD loss + Target Net sync execute cleanly per step/episode.
4. **Automatic Persistence:** Episode histories (`.jsonl`), configs (`.json`), checkpoints (`.pt`), 5W1H summaries, and figures (`.png`) persist automatically to `labs/<lab>/docs/exp/<experiment>/` (`runs/` and `checkpoints/` gitignored).

---

## 5. Interfaces / APIs

Target clean, self-contained interfaces per lab:

| Interface Type | Recommended Contract | Notes |
| :--- | :--- | :--- |
| **Agent Interface** | `select_action(state, explore: bool = True) -> int`, `update(...) -> dict` | Decouples algorithm logic from the Gymnasium rollout loop |
| **Buffer Interface** | `ReplayBuffer.push(s, a, r, s_next, done)`, `.sample(batch_size)` | Reusable between Lab 3 (§3.3) and Lab 4 (§4.3) without circular deps |
| **CLI Runner** | `python -m labs.<lab>.src.<script> --seed 42 --episodes 500` | Every run creates `docs/exp/<exp>/runs/<ts>_<run>/` (gitignored) |
| **Lab Test Suite** | `pytest labs/<lab>/tests -v` | Runs fast (<10s) synthetic/1-episode smoke tests on CPU |

---

## 6. Milestones & Phase Roadmap (MVP First)

Track detailed specs in `labs/<lab>/docs/phases/` and live progress in `labs/<lab>/docs/progress/` as needed:

| Milestone | Lab Track | MVP Deliverable | Full / Ablation Deliverable | Status |
| :--- | :--- | :--- | :--- | :--- |
| Milestone 1 | [Lab 1](../labs/lab1_rl_foundations/README.md) | Env inspection + Random Agent (`>=100` eps) + 10-bin CartPole VI/PI | Bin resolution trade-off, sample budget, VI vs. PI benchmarks + all answers | [Completed](../labs/lab1_rl_foundations/docs/progress/LAB1_STATUS.md) |
| Milestone 2 | [Lab 2](../../labs/lab2_single_agent_rl/README.md) | `FrozenLake-v1` Q-Learning & SARSA scripts + combined curve | `is_slippery=True` safety test + $\epsilon$-decay sweeps + all 5 answers | Ready to Start |
| Milestone 3 | [Lab 3](../../labs/lab3_value_based_rl/README.md) | `TD(0)` vs. MC + `n-step` (`n=1,3,5`) + basic MLP `Q_\theta` | Hyperparameter plots + all §3.1/3.2/3.3 analysis answers | Ready to Start |
| Milestone 4 | [Lab 4](../../labs/lab4_dqn/README.md) | PyTorch DQN (`Replay` + `Target Net`) solving `CartPole-v1` | Replay/Target ablations, `lr`/`decay`/`batch` sweeps, `LunarLander-v3` | Ready to Start |

---

## 7. Technical Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation / Fallback Plan |
| :--- | :---: | :---: | :--- |
| **State Discretization Curse of Dimensionality (Lab 1 & Lab 3.1)** | High | Medium | Keep default bins modest (`10^4 = 10,000` states) and collect sufficient exploration samples; document unvisited-state fallback (`default=0`). |
| **`FrozenLake-v1` High Variance with `is_slippery=True` (Lab 2)** | High | Medium | Train across sufficient episodes (`>= 5,000–20,000`) with gradual $\epsilon$-decay and plot moving averages across multiple seeds. |
| **Box2D Installation Issues on Windows (`LunarLander-v3`, Lab 4)** | Medium | Medium | Verify `CartPole-v1` MVP first; install `swig` / prebuilt wheels for `gymnasium[box2d]` when enabling Box2D tasks. |
| **`BipedalWalker-v3` Continuous Action Space vs. Vanilla DQN (Lab 4)** | High | High | Lab 4 PDF mentions `BipedalWalker`, whose native action space is continuous `Box(4,)` while discrete DQN requires discrete actions. Flag early: either test discretized action wrapper or document why continuous control requires PPO/SAC instead of vanilla DQN. |
| **Team Merge Conflicts / Tangled Code Across 7 Members** | Medium | High | Strict Multi-Track isolation (`labs/lab1..lab4/`), small PRs/branches per member/task, and mandatory AI usage log updates in `docs/AI-Human-logs/<member>.md`. |
