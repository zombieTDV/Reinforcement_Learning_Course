# Lab 1 — Nền tảng Reinforcement Learning (`lab1_rl_foundations`)

- **Motivation/Background**: Build foundational intuition for the Agent–Environment loop, Markov Decision Processes (MDPs), state discretization, empirical transition/reward estimation, and Dynamic Programming on continuous/discrete Gymnasium tasks.
- **Purpose**: Track specification, implementation map, exercises, and analysis questions for Lab 1 ([docs/assignments/Lab1.pdf](../../docs/assignments/Lab1.pdf)).
- **Overview Pipeline**: Env Inspection (`CartPole-v1`, `MountainCar-v0`) → Random Agent (`>= 100` episodes) → CartPole MDP + State Discretization (`10^4` bins) → Empirical Model-Based MDP ($\hat{P}, \hat{R}$) → Value Iteration & Policy Iteration vs. Random Agent.
- **Detailed Plan**: §1 Objectives; §2 Environments & Dependencies; §3 Exercises; §4 Analysis Questions; §5 Module & Experiment Layout; §6 Reproduction.
- **References**: [Assignment](../../docs/assignments/Lab1.pdf), [definition](../../docs/DEFINE.md), [design](../../docs/DESIGN.md), [reporting rules](../../agents/rules/RESULTS_REPORTING.md).
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-13T21:43:10+07:00

---

## 1. Objectives

- Understand the **Agent–Environment** interaction model.
- Work with **Gymnasium** environments (`CartPole-v1`, `MountainCar-v0`).
- Analyze **State – Action – Reward – Episode** dynamics.
- Implement a **Random Agent** baseline and plot its learning curve.
- Model CartPole as an **MDP** and discretize its continuous 4D state space into bins (`10^4 = 10,000` states).
- Estimate an empirical model ($\hat{P}(s' \mid s, a)$, $\hat{R}(s, a)$) from transitions and apply **Dynamic Programming** (**Value Iteration** & **Policy Iteration**).

---

## 2. Environments & Libraries

- **Libraries:** Gymnasium, NumPy and Matplotlib for the experiments, PyYAML for configuration and PyTorch for portable checkpoints.
- **Environments:**
  - [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) has a four-dimensional continuous state, two discrete actions and a reward of `+1` per step, including the terminal step.
  - [MountainCar-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car/) has a two-dimensional continuous state, three discrete actions and a reward of `-1` per step, including the terminal step.

---

## 3. Practical Exercises

1. **Setup & Environment Inspection (`CartPole-v1`, `MountainCar-v0`):**
   - Print `observation_space`, `action_space`, `reward`, and episode termination/truncation conditions (`terminated`, `truncated`).
2. **Random Agent & RL Loop (both environments):**
   - Implement a Random Agent and run `>= 100` episodes on each environment.
   - Plot learning curves (episode reward & moving average per episode).
3. **MDP & Dynamic Programming for CartPole:**
   - **Formulate MDP:** define $S, A, R$, and terminal condition.
   - **State Discretization:** bin each of the 4 state dimensions (e.g., `10` bins per dimension $\rightarrow 10^4 = 10,000$ discrete states) and map continuous observations to a discrete state index.
   - **Model-Based MDP Estimation:** collect transitions $(s, a, r, s')$ and estimate:
     - $\hat{P}(s' \mid s, a) = \text{count}(s, a, s') / \text{count}(s, a)$
     - $\hat{R}(s, a)$
   - **Dynamic Programming:** implement **Value Iteration** ($V_{k+1}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a)[\hat{R}(s, a) + \gamma V_k(s')]$) and **Policy Iteration** (Policy Evaluation + Policy Improvement).
   - **Evaluate & Compare:** compare DP policy vs. Random Agent on mean reward, convergence speed, and stability.

---

## 4. Required Analysis Questions

1. **Environment Inspection:** Observation dimensionality? Continuous vs. discrete state/action spaces? Reward calculation? Episode termination conditions?
2. **Random Agent:** What is the mean reward? Is there any upward trend? Does a random agent converge? Why is a learned policy necessary?
3. **MDP & Discretization:** Why is CartPole not a finite MDP and why can't DP be applied directly? What happens as the number of bins increases (accuracy vs. compute cost trade-off)?
4. **Empirical Model Estimation:** How many samples are needed for a good estimate? How accurate is the estimated transition/reward model?
5. **DP Comparison & Algorithm Nature:**
   - Which converges faster and which costs more compute: Value Iteration or Policy Iteration?
   - Does DP require an environment model and why must transition probabilities be estimated first?
   - Is DP feasible for very large state spaces (e.g. `100,000` states) or continuous environments?
   - What are the biggest strengths and weaknesses of model-based DP?

---

## 5. Lab Layout

- [Code](src/), [tests](tests/), [configuration](configs/config_lab1.yaml) and [design](docs/phases/01_LAB1_FOUNDATIONS.md).
- [Phase 1 presentation report](docs/PHASE1_REPORT.md), [Phase 2 presentation report](docs/PHASE2_REPORT.md), [full report and answers](docs/ANALYSIS_ANSWERS.md), [status](docs/progress/LAB1_STATUS.md) and [results index](experiments/lab1_foundations/results/README.md).

## 6. Implementation & Reproduction

For Phase 1 only, open PowerShell at the repo root. If a virtual environment is needed, install the three dependencies at the versions used in the report.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .\.venv\Scripts\python.exe gymnasium==1.4.0 numpy==2.5.5 matplotlib==3.11.2
& '.\.venv\Scripts\python.exe' -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seeds 42 1042 2042
```

If `.venv` already has the Phase 1 dependencies, run the last line. The command prints the summary path and saves episode logs, an example step trace for each environment, and reward curves in the run directory. Use `--seed 42` to reproduce the original single seed baseline.

For the full lab, run from the repository root in Python 3.11 or 3.12 after following [SETUP](../../SETUP.md).

```powershell
python -m labs.lab1_rl_foundations.src.env_inspection
python -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seed 42
python -m labs.lab1_rl_foundations.src.run_lab1
python -m labs.lab1_rl_foundations.src.run_study
python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu"
ruff check src labs tests
```

The [single run CLI](src/run_lab1.py) reads the default [YAML](configs/config_lab1.yaml) and accepts overrides such as `--seed 123` and `--bins 12`. Add `--resume` with the same settings, or pass an explicit run directory, to continue from the last completed stage. `--force-resume` replays later stages from the checkpoint with the lowest observed Bellman residual. Each stage is seeded from the run config. The algorithms have no optimizer state.

The [study CLI](src/run_study.py) runs 33 cases and exports stable CSV, JSON and PNG files. Add `--resume` to reuse finished cases and continue interrupted ones. Add `--output-root <folder>` for custom experiments. The [results index](experiments/lab1_foundations/results/README.md) describes the artifacts and the CPU evaluation protocol.
