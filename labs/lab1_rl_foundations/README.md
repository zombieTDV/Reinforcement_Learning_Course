# Lab 1 — Nền tảng Reinforcement Learning (`lab1_rl_foundations`)

- **Motivation/Background**: Build foundational intuition for the Agent–Environment loop, Markov Decision Processes (MDPs), state discretization, empirical transition/reward estimation, and Dynamic Programming on continuous/discrete Gymnasium tasks.
- **Purpose**: Track specification, implementation map, exercises, and analysis questions for Lab 1 ([docs/assignments/Lab1.pdf](../../docs/assignments/Lab1.pdf)).
- **Overview Pipeline**: Env Inspection (`CartPole-v1`, `MountainCar-v0`) → Random Agent (`>= 100` episodes) → CartPole MDP + State Discretization (`10^4` bins) → Empirical Model-Based MDP ($\hat{P}, \hat{R}$) → Value Iteration & Policy Iteration vs. Random Agent.
- **Detailed Plan**: §1 Objectives; §2 Environments & Dependencies; §3 Exercises; §4 Analysis Questions; §5 Module & Experiment Layout.
- **References**: `docs/assignments/Lab1.pdf`, `docs/DEFINE.md`, `docs/DESIGN.md`, `agents/rules/RESULTS_REPORTING.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-10T18:30:00+07:00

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

- **Libraries:** `gymnasium`, `numpy`, `matplotlib`
- **Environments:**
  - `CartPole-v1` (4-D continuous state: cart position, cart velocity, pole angle, pole angular velocity; discrete action space `{0, 1}`; reward `+1` per non-terminal step)
  - `MountainCar-v0` (2-D continuous state; discrete action space `{0, 1, 2}`; negative step reward until goal)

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

- Code: `labs/lab1_rl_foundations/src/`
- Tests: `labs/lab1_rl_foundations/tests/`
- Configs: `labs/lab1_rl_foundations/configs/`
- Notebooks (analysis/plots only): `labs/lab1_rl_foundations/notebooks/`
- Docs: `labs/lab1_rl_foundations/docs/` (`phases/`, `progress/`, `experiments/`, `bugs/`)
- Experiment outputs: `labs/lab1_rl_foundations/experiments/<experiment>/` (`runs/`, `results/`, `plots/`, `checkpoints/`)
