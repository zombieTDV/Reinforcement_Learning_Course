# Lab 4 — Deep Q-Network (`lab4_dqn`)

- **Motivation/Background**: Combine neural Q-function approximation with **Experience Replay** and a periodically synced **Target Network** to stabilize Deep RL training and run systematic ablations.
- **Purpose**: Track specification, DQN components, ablation experiments, and analysis questions for Lab 4 ([docs/assignments/Lab4.pdf](../../docs/assignments/Lab4.pdf)).
- **Overview Pipeline**: `Q-network` (`4.1`) → Basic DQN (`4.2`) → `+ Experience Replay` (`4.3`) → `+ Target Network` (`4.4`) → Ablations & Hyperparameter Sensitivity (`4.5`).
- **Detailed Plan**: §1 Objectives; §2 Environments & Important Note; §3 Core Components & Ablations; §4 Required Analysis Questions; §5 Lab Layout.
- **References**: `docs/assignments/Lab4.pdf`, `docs/DEFINE.md`, `docs/DESIGN.md`, `agents/rules/LOGGING_CHECKPOINT_RULES.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-10T18:30:00+07:00

---

## 1. Objectives

- Understand why tabular Q-learning breaks down in large/continuous state spaces.
- Implement the 3 pillars of **Deep Q-Network (DQN)** in PyTorch:
  1. **Q-Function Approximation** ($Q_\theta(s, a)$ MLP)
  2. **Experience Replay** (`(s, a, r, s', done)` buffer + random mini-batch sampling)
  3. **Target Network** (fixed $Q_{\theta^-}$ updated via `target_net <- q_net` every $N$ steps)
- Run controlled **ablations** and hyperparameter sensitivity studies to understand Deep RL training stability.

---

## 2. Environments & Compatibility Note

- **Primary Discrete-Action Environments:**
  - `CartPole-v1` (4-D state, 2 discrete actions — primary MVP target)
  - `LunarLander-v3` *(PDF lists `LunaLander`; requires `gymnasium[box2d]` — 8-D state, 4 discrete actions)*
- **Technical Caveat (`BipedalWalker-v3`):**
  - The lab PDF also mentions `BipedalWalker`, whose standard Gymnasium action space (`Box(4,)`) is **continuous**, whereas standard discrete DQN computes $\max_a Q(s', a)$ over discrete actions. Document whether `BipedalWalker-v3` is handled via action discretization, excluded/flagged in analysis, or paired with a continuous-control baseline (PPO/SAC), and do not silently mix incompatible action spaces.

---

## 3. Core Exercises & Ablation Matrix

1. **§4.1 Q-Network Architecture & Forward Pass Test:** Input state vector $\rightarrow$ FC + ReLU layers $\rightarrow$ $|A|$ Q-values.
2. **§4.2 Basic DQN:** Training loop, $\epsilon$-greedy exploration, TD MSE loss & backpropagation on `CartPole-v1`.
3. **§4.3 Experience Replay:** Replay buffer `(s, a, r, s', done)` + mini-batch updates.
4. **§4.4 Target Network:** Periodic hard update `target_net <- q_net` every $N$ steps; compare stability vs. no target network.
5. **§4.5 Evaluation & Systematic Ablations:**
   - Plot **Reward vs. Episode** and **Loss vs. Iteration**.
   - Compare **DQN vs. Random Agent** and **DQN vs. Tabular Q-Learning**.
   - Controlled ablations (single-variable changes):
     1. Disable Experience Replay
     2. Disable Target Network
     3. Sweep `learning_rate`, `epsilon_decay`, and `batch_size`

---

## 4. Required Analysis Questions

- **Q-Network & Basic DQN:** Limits of Q-tables, function approximation, output dim $= |A|$, ReLU role, generalization, $\max Q(s', a)$ target, bootstrapping, unstable moving targets.
- **Experience Replay:** Why not train online step-by-step? Sample correlation in RL, how replay helps convergence, effect of buffer size.
- **Target Network:** Why fixed target reduces oscillation, failure mode without target net, effect of updating target net too frequently.
- **Evaluation:** Interpreting loss vs. reward curves, why Deep RL is harder to stabilize than tabular RL, and **overestimation bias**.

---

## 5. Lab Layout

- Code: `labs/lab4_dqn/src/`
- Tests: `labs/lab4_dqn/tests/`
- Configs: `labs/lab4_dqn/configs/`
- Notebooks (analysis/plots only): `labs/lab4_dqn/notebooks/`
- Docs: `labs/lab4_dqn/docs/` (`phases/`, `progress/`, `experiments/`, `bugs/`)
- Experiment outputs: `labs/lab4_dqn/experiments/<experiment>/` (`runs/`, `results/`, `plots/`, `checkpoints/`)
