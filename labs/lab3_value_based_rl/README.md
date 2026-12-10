# Lab 3 — Value-Based Reinforcement Learning (`lab3_value_based_rl`)

- **Motivation/Background**: Master bootstrapping, Monte Carlo vs. TD bias/variance trade-offs, multi-step n-step returns, and neural network Q-function approximation as the direct bridge to Deep Q-Networks (Lab 4).
- **Purpose**: Track specification, three core algorithm groups, exercises, and analysis questions for Lab 3 ([docs/assignments/Lab3.pdf](../../docs/assignments/Lab3.pdf)).
- **Overview Pipeline**: `TD(0)` vs. Monte Carlo Prediction → `n-step Q-learning` (`n = 1, 3, 5`) → PyTorch MLP `Q_\theta(s, a)` + simple Replay Buffer on `CartPole-v1`.
- **Detailed Plan**: §1 Objectives; §2 Environment & Stack; §3 Exercises (3.1, 3.2, 3.3); §4 Key Analysis Questions; §5 Lab Layout.
- **References**: `docs/assignments/Lab3.pdf`, `docs/DEFINE.md`, `docs/DESIGN.md`, `agents/rules/PYTORCH_FRAMEWORK_RULES.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-10T18:30:00+07:00

---

## 1. Objectives

- Understand **bootstrapping** in TD learning.
- Distinguish **TD(0)**, **n-step RL**, and **Monte Carlo** along bias, variance, and online suitability.
- Understand why **function approximation** is needed when states are large or continuous.
- Build PyTorch Q-approximation skills in preparation for full DQN (Lab 4).

---

## 2. Environment & Stack

- **Environment:** `CartPole-v1` (Gymnasium)
- **Framework:** PyTorch (with deterministic seeding & device rules per `agents/rules/PYTORCH_FRAMEWORK_RULES.md`)

---

## 3. Core Modules & Exercises

### 3.1 — Temporal Difference Learning (`TD(0)`)
- Implement discretized value table $V(s)$ for CartPole and online update $V(s) \leftarrow V(s) + \alpha [r + \gamma V(s') - V(s)]$.
- Implement **Monte Carlo Prediction** baseline for comparison.
- Plot TD(0) vs. MC estimation error / learning curves over episodes.

### 3.2 — n-step Q-Learning
- Implement an **n-step buffer** handling partial episodes when `terminated`/`truncated` occurs before $n$ steps.
- Compute $G_t^{(n)} = r_t + \gamma r_{t+1} + \dots + \gamma^{n-1} r_{t+n-1} + \gamma^n \max_a Q(s_{t+n}, a)$.
- Compare **$n = 1, 3, 5$** against **TD(0)** and plot learning curves.

### 3.3 — Q-Function Approximation with Neural Network
- Build a PyTorch MLP $Q_\theta(s, a)$ (Input: 4-D state vector $\rightarrow$ Fully-Connected + ReLU hidden layers $\rightarrow$ Output: $|A|$ Q-values).
- Implement a simple **replay buffer** and train $Q_\theta$ with Bellman MSE loss $L = (r + \gamma \max_a Q(s', a) - Q(s, a))^2$.
- Compare against tabular Q-learning and plot **loss** and **episode reward** curves.

---

## 4. Required Analysis Questions (Summary)

- **§3.1 TD(0) (15 questions):** Bootstrapping, TD(0) vs. MC update & bias/variance & online learning, effect of $\alpha$ and $\gamma \to 1$, state discretization on CartPole, error convergence with more episodes, action-value applicability, sparse reward failure modes.
- **§3.2 n-step Q-Learning (14 questions):** Idea of n-step return vs. TD(0) & MC, bias/variance shift as $n$ grows, role of $\max Q$, faster reward propagation, n-step buffer edge case on early termination, comparing $n=1,3,5$, when to use small vs. large $n$, long-episode suitability.
- **§3.3 Q-Network (11 questions):** Limits of Q-tables on continuous states, function approximation, MLP output size $= |A|$, role of ReLU, MSE loss & $\max Q(s', a)$ target, instability when target shifts rapidly, Q-network vs. Q-table (generalization & speed), reading loss and reward curves.

---

## 5. Lab Layout

- Code: `labs/lab3_value_based_rl/src/`
- Tests: `labs/lab3_value_based_rl/tests/`
- Configs: `labs/lab3_value_based_rl/configs/`
- Notebooks (analysis/plots only): `labs/lab3_value_based_rl/notebooks/`
- Docs: `labs/lab3_value_based_rl/docs/` (`phases/`, `progress/`, `experiments/`, `bugs/`)
- Experiment outputs: `labs/lab3_value_based_rl/experiments/<experiment>/` (`runs/`, `results/`, `plots/`, `checkpoints/`)
