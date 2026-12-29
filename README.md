# Reinforcement Learning Course — Multi-Track Repository

- **Motivation/Background**: Built from **Project_template** using the **Multi-Track / Feature-Modular** architecture so all 7 team members can build, test, and analyze Labs 1–4 independently without code tangling.
- **Purpose**: Central project overview, problem statement, 4-lab track index, 7-member team roster & AI usage logs, installation/test manual, and empirical results hub.
- **Instructor:** PhD Nguyễn Thị Khánh Tiên (`tienntk@ut.edu.vn`)
- **Team Members (7):** Vuong, Manh, Uyen, Tuan, Huy, Thanh, Nhat
- **References**: `docs/DEFINE.md`, `docs/DESIGN.md`, `docs/assignments/`, `docs/AI-Human-logs/`, `agents/rules/`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-13T19:35:00+07:00

---

## 1. Project Overview & Problem Statement

- **Project Summary:** A structured Python + PyTorch + Gymnasium workspace covering all 4 practical labs of the Reinforcement Learning course—progressing from MDPs and Dynamic Programming to Tabular TD Control, Multi-Step Value-Based RL, and stabilized Deep Q-Networks (DQN).
- **Problem Statement:** RL experiments easily suffer from tangled scripts, unseeded randomness, lost plots/checkpoints, and unclear team attribution. This repository isolates each lab into a self-contained track (`labs/lab*`) while enforcing shared engineering rules, 5W1H result reporting, automated smoke tests, and per-member AI usage accountability.

---

## 2. Main Features & 4-Lab Tracks

| Track | Folder | Topic | Environments & Methods | Assignment PDF |
| :--- | :--- | :--- | :--- | :--- |
| **Lab 1** | [`labs/lab1_rl_foundations/`](labs/lab1_rl_foundations/README.md) | Nền tảng RL | `CartPole-v1`, `MountainCar-v0` · Random Agent, Discretized MDP, VI & PI | [Lab1.pdf](docs/assignments/Lab1.pdf) |
| **Lab 2** | [`labs/lab2_single_agent_rl/`](labs/lab2_single_agent_rl/README.md) | Single-Agent RL | `FrozenLake-v1` (`is_slippery=True`) · Q-Learning (off-policy) & SARSA (on-policy) | [Lab2.pdf](docs/assignments/Lab2.pdf) |
| **Lab 3** | [`labs/lab3_value_based_rl/`](labs/lab3_value_based_rl/README.md) | Value-Based RL | `CartPole-v1` · `TD(0)` vs. MC, `n-step Q-learning` (`n=1,3,5`), PyTorch `Q_\theta` | [Lab3.pdf](docs/assignments/Lab3.pdf) |
| **Lab 4** | [`labs/lab4_dqn/`](labs/lab4_dqn/README.md) | Deep Q-Network | `CartPole-v1`, `LunarLander-v3` · DQN, Experience Replay, Target Net, Ablations | [Lab4.pdf](docs/assignments/Lab4.pdf) |

---

## 3. System Architecture

```mermaid
flowchart LR
    GOV["agents/ (Constitutional Rules & Templates)"]
    SPECS["docs/ (DEFINE.md, DESIGN.md, assignments/, AI-Human-logs/)"]
    UTILS["src/utils/ (Shared Seed, RunLogger, Helpers)"]
    LABS["labs/lab{1..4}_*/ (Isolated src/, tests/, configs/, experiments/)"]

    GOV --> LABS
    SPECS --> LABS
    UTILS --> LABS
```

---

## 4. Folder Structure

```text
Reinforcement_Learning_Course/
├── agents/                        # Immutable governance rules & document templates
├── docs/
│   ├── README.md                  # Master docs index
│   ├── DEFINE.md                  # Course-wide problem, I/O, constraints, eval criteria
│   ├── DESIGN.md                  # Multi-Track architecture, APIs, milestones, risks
│   ├── assignments/               # Original lab PDFs (Lab1.pdf .. Lab4.pdf)
│   ├── AI-Human-logs/             # Per-member AI usage accountability logs (7 members)
│   ├── references/                # Tool guides, API recipes, & Git/CI SOPs
│   └── shared/                    # Agent setup SOP & handoff template
├── labs/                          # Multi-Track self-contained lab units
│   ├── lab1_rl_foundations/       # src/, tests/, configs/, notebooks/, docs/, experiments/<exp>/
│   ├── lab2_single_agent_rl/      # src/, tests/, configs/, notebooks/, docs/, experiments/<exp>/
│   ├── lab3_value_based_rl/       # src/, tests/, configs/, notebooks/, docs/, experiments/<exp>/
│   └── lab4_dqn/                  # src/, tests/, configs/, notebooks/, docs/, experiments/<exp>/
├── src/                           # Shared repository utilities (src/utils/)
├── requirements/                  # Dependency specs (base.txt includes gymnasium & torch)
├── pyproject.toml                 # Editable packaging discovering src* and labs*
└── tests/                         # Global repository smoke tests (tests/test_smoke.py)
```

---

## 5. Installation, Run & Test

### Installation
```bash
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # Windows (source .venv/bin/activate on Linux/macOS)

# 2. Install dependencies & editable package
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Optional (for Lab 4 LunarLander-v3 Box2D environment):
# pip install "gymnasium[box2d]"
```

### Run & Verify
```bash
# Repository-wide smoke tests
pytest tests/ -v -m "not gpu"

# Lab-specific tests (run independently per lab)
pytest labs/lab1_rl_foundations/tests -v
pytest labs/lab2_single_agent_rl/tests -v
pytest labs/lab3_value_based_rl/tests -v
pytest labs/lab4_dqn/tests -v

# Linter & package import check
ruff check src labs tests
python -c "import src, labs; print('Multi-track imports verified!')"
```

---

## 6. Example Input / Output

```bash
python -m labs.lab1_rl_foundations.legacy.run_random --env CartPole-v1 --episodes 100 --seed 42
python -m labs.lab1_rl_foundations.legacy.run_study
```
- **Output Artifacts:** Run logs & JSONL history in `labs/lab1_rl_foundations/experiments/<exp>/runs/`, 5W1H summary JSON in `results/`, and reward curve PNG in `plots/`.

---

## 7. Results (5W1H Summary)

Populate as each lab milestone completes per [agents/rules/RESULTS_REPORTING.md](agents/rules/RESULTS_REPORTING.md):

| Lab Track | Environment | Algorithm / Baseline | Key Metric | Artifact Path |
| :--- | :--- | :--- | :---: | :--- |
| Lab 1 | `CartPole-v1` / `MountainCar-v0` | Random vs. VI / PI | [CartPole return, convergence, and model fit](labs/lab1_rl_foundations/docs/reports/ANALYSIS_ANSWERS.md) | [Study results](labs/lab1_rl_foundations/experiments/lab1_foundations/results/README.md) |
| Lab 2 | `FrozenLake-v1` (`is_slippery=True`) | Q-Learning vs. SARSA | `TBD` | `labs/lab2_single_agent_rl/experiments/` |
| Lab 3 | `CartPole-v1` | TD(0) / n-step / Q-Net | `TBD` | `labs/lab3_value_based_rl/experiments/` |
| Lab 4 | `CartPole-v1` / `LunarLander-v3` | DQN + Ablations | `TBD` | `labs/lab4_dqn/experiments/` |

---

## 8. Team & Per-Member AI Usage Logs

Every member documents AI tool usage, prompt goals, AI-generated components, human edits, and validation under [`docs/AI-Human-logs/`](docs/AI-Human-logs/README.md):

- [Vuong](docs/AI-Human-logs/vuong.md) · [Manh](docs/AI-Human-logs/manh.md) · [Uyen](docs/AI-Human-logs/uyen.md) · [Tuan](docs/AI-Human-logs/tuan.md) · [Huy](docs/AI-Human-logs/huy.md) · [Thanh](docs/AI-Human-logs/thanh.md) · [Nhat](docs/AI-Human-logs/nhat.md)

---

## 9. Limitations & Future Improvements

- **Known Caveat:** Lab 4's assignment sheet mentions `BipedalWalker`, whose Gymnasium action space is continuous (`Box(4,)`) whereas vanilla DQN handles discrete actions; verify discrete action environments (`CartPole-v1`, `LunarLander-v3`) first and explicitly document any discretization or continuous-control extension.
- **Future Improvements:** Add cross-lab shared plotting/benchmarking helpers under [`src/utils/`](src/utils/README.md) once all 4 lab MVPs pass.
