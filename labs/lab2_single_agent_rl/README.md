# Lab 2 — Single-Agent Reinforcement Learning (`lab2_single_agent_rl`)

- **Motivation/Background**: Transition from model-based DP to model-free Temporal Difference (TD) tabular control, contrasting off-policy Q-Learning and on-policy SARSA under stochastic transitions (`FrozenLake-v1`).
- **Purpose**: Track specification, exercises, and analysis questions for Lab 2 ([docs/assignments/Lab2.pdf](../../docs/assignments/Lab2.pdf)).
- **Overview Pipeline**: `FrozenLake-v1` (4×4 & 8×8, `is_slippery=True`) → Off-policy Q-Learning → On-policy SARSA → ε-decay sensitivity & safety comparison.
- **Detailed Plan**: §1 Objectives; §2 Environment; §3 Exercises; §4 Analysis Questions; §5 Lab Layout.
- **References**: `docs/assignments/Lab2.pdf`, `docs/DEFINE.md`, `docs/DESIGN.md`, `agents/rules/RESULTS_REPORTING.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-10T18:30:00+07:00

---

## 1. Objectives

- Represent discrete RL problems with a **Q-table** ($|S| \times |A|$).
- Implement and tune **$\epsilon$-greedy exploration** with decay.
- Contrast **Off-policy** (`Q-learning`) vs. **On-policy** (`SARSA`) Temporal Difference (TD) Control.
- Understand learning from the executed next action vs. the hypothetical greedy optimal action.
- Build the tabular foundation for Deep Q-Learning (Lab 4).

---

## 2. Environment

- **`FrozenLake-v1`** (Gymnasium):
  - **State space:** Discrete (`16` states for 4×4, `64` states for 8×8).
  - **Action space:** Discrete (`4` movement directions: Left, Down, Right, Up).
  - **Reward:** `+1` on reaching `GOAL`, `0` otherwise.
  - **Dynamics:** Stochastic when `is_slippery=True`.

---

## 3. Practical Exercises

1. **Exercise 1 — Q-Learning on `FrozenLake-v1`:**
   - Initialize $Q(s, a) = 0$, start $\epsilon = 1.0$, and decay $\epsilon$ after each episode.
   - Implement the off-policy TD update and verify Q-table convergence, optimal path visualization/policy arrows, and rising win rate.
2. **Exercise 2 — SARSA on `FrozenLake-v1`:**
   - Implement on-policy SARSA: $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma Q(s', a') - Q(s, a)]$, $s \leftarrow s', a \leftarrow a'$.
   - Plot Q-Learning vs. SARSA learning curves on the **same figure**.
   - Compare behavior when `is_slippery=True`.
   - Sweep / vary $\epsilon$ decay schedules and analyze stability, convergence speed, and why SARSA learns "safer" paths near holes.

---

## 4. Required Analysis Questions

1. Explain how Q-Learning works and why it is classified as **off-policy**.
2. Compare the Q-value update equations of **Q-Learning** and **SARSA**, and explain how the difference shapes the learned policy.
3. Explain the role of **$\epsilon$-greedy**: what happens when $\epsilon$ is too large or too small?
4. In high-risk environments (many danger/hole states that cause reward loss), does Q-Learning or SARSA learn a safer policy? Why?
5. If a post-training episode reward curve **oscillates strongly** or **fails to increase over time**, give **3 possible causes** and how to fix each.

---

## 5. Lab Layout

- Code: `labs/lab2_single_agent_rl/src/`
- Tests: `labs/lab2_single_agent_rl/tests/`
- Configs: `labs/lab2_single_agent_rl/configs/`
- Notebooks (analysis/plots only): `labs/lab2_single_agent_rl/notebooks/`
- Docs: `labs/lab2_single_agent_rl/docs/` (`phases/`, `progress/`, `experiments/`, `bugs/`)
- Experiment outputs: `labs/lab2_single_agent_rl/experiments/<experiment>/` (`runs/`, `results/`, `plots/`, `checkpoints/`)
