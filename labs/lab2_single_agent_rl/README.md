# Lab 2 — Single-Agent Reinforcement Learning (`lab2_single_agent_rl`)

- **Motivation/Background**: Transition from model-based DP to model-free Temporal Difference (TD) tabular control, contrasting off-policy Q-Learning and on-policy SARSA under stochastic transitions (`FrozenLake-v1`).
- **Purpose**: Track specification, exercises, and analysis questions for Lab 2 ([docs/assignments/Lab2.pdf](../../docs/assignments/Lab2.pdf)).
- **Overview Pipeline**: `FrozenLake-v1` (4×4 & 8×8, `is_slippery=True`) → Off-policy Q-Learning → On-policy SARSA → ε-decay sensitivity & safety comparison.
- **Detailed Plan**: §1 Objectives; §2 Environment; §3 Exercises; §4 Analysis Questions; §5 Lab Layout; §6 How to Run; §7 Code Map & Reading Order.
- **References**: `docs/assignments/Lab2.pdf`, `docs/DEFINE.md`, `docs/DESIGN.md`, `agents/rules/RESULTS_REPORTING.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-20T21:00:00+07:00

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
- Docs: `labs/lab2_single_agent_rl/docs/` (`phases/`, `progress/`, `exp/`, `bugs/`)
- Experiment outputs: `labs/lab2_single_agent_rl/docs/exp/<experiment>/` (`README.md`, `plots/`, `results/`; `runs/` and `checkpoints/` gitignored)

---

## 6. How to Run

Run from the repository root (Python ≥ 3.9, `gymnasium`, `numpy`, `matplotlib`, `pytest`):

```bash
# Smoke run (~30 s): fewer episodes, 2 seeds
python -m labs.lab2_single_agent_rl.src.run_lab2 --quick

# Full run (a few minutes on CPU): 5 seeds, EXP 1–4
python -m labs.lab2_single_agent_rl.src.run_lab2

# Full run + FrozenLake 8x8 (EXP 5, ~15 min on CPU)
python -m labs.lab2_single_agent_rl.src.run_lab2 --with-8x8

# Only FrozenLake 8x8 (EXP 5); seeds run in parallel
python -m labs.lab2_single_agent_rl.src.run_lab2 --only-8x8

# Unit tests
python -m pytest labs/lab2_single_agent_rl/tests -q
```

Each run writes a new timestamped folder `docs/exp/lab2_td_control/runs/<YYYYMMDD_HHMMSS>_<name>/` (gitignored) containing `plots/*.png`, `results/summary.json`, and `results/q_tables.npz`.

| Experiment | Assignment item | Plot |
|---|---|---|
| EXP 1 | Bài 1: Q-learning, Q-table convergence, rising win rate, learned path | `exp1_q_learning.png` |
| EXP 2 | Bài 2: Q-learning vs SARSA on the same figure, `is_slippery` False/True | `exp2_qlearning_vs_sarsa.png`, `exp2_policies_slippery.png` |
| EXP 3 | Bài 2: varying ε decay | `exp3_epsilon_decay.png` |
| EXP 4 | Bài 2 / Câu 4: why SARSA is "safer" (CliffWalking, same setting as the figure in the assignment) | `exp4_cliffwalking_safety.png` |
| EXP 5 | Optional: FrozenLake 8x8 | `exp5_frozenlake_8x8.png` |

Answers to the analysis questions: [docs/LAB2_ANSWERS.md](docs/LAB2_ANSWERS.md).

### Slide deck

[docs/FINAL_REPORT_SLIDE.html](docs/FINAL_REPORT_SLIDE.html) answers the assignment question by question (31 slides, single offline file).

- **Keys:** `←` `→` change slide, `S` open the speaker-notes window, `F` full screen, `Home` / `End` first / last slide. Click a figure to zoom in; click again or press `Esc` to close.
- **Edit:** change `docs/slides/slides_content.py`, then rebuild with `python -m labs.lab2_single_agent_rl.docs.slides.build_slides`. Code snippets and result tables are pulled from `src/` and `summary.json` at build time.

### Interactive demo

```bash
python -m labs.lab2_single_agent_rl.demo.server        # opens http://127.0.0.1:8020/
```

- **Maps:** 4×4 non-slippery, 4×4 slippery, 8×8 slippery, CliffWalking.
- **Players:** you (arrow keys), Q-learning, SARSA, random.
- **Parameters:** edit episodes, α, γ, ε and seed, then press **Train** to learn a new Q-table live.
- **Đặt về tốt nhất:** restores the lab's best parameters and the matching pre-trained Q-table (`demo/best_q_tables.npz`) for the selected map and algorithm.

---

## 7. Code Map & Reading Order

Read the files in this order. Each one is short and only depends on files above it:

1. [src/common.py](src/common.py): environment factories, `TrainConfig` (hyperparameters), `TrainingResult` (what training returns), `is_fall()`.
2. [src/exploration.py](src/exploration.py): `greedy_action` (random tie-breaking), `epsilon_greedy_action`, `decay_epsilon`.
3. [src/evaluation.py](src/evaluation.py): greedy-policy evaluation (win rate) and greedy path extraction.
4. [src/q_learning.py](src/q_learning.py): **Bài 1**, `q_learning_update` + `train_q_learning`.
5. [src/sarsa.py](src/sarsa.py): **Bài 2**, `sarsa_update` + `train_sarsa`. Same structure as Q-learning; the 3 differences are tagged `[KHÁC 1..3]`.
6. [src/value_iteration.py](src/value_iteration.py): exact V* (reference only, used to prove the Q-table converged).
7. [src/plotting.py](src/plotting.py): plotting helpers.
8. [src/run_lab2.py](src/run_lab2.py): runs EXP 1–5 and saves plots and results.
9. [tests/test_td_agents.py](tests/test_td_agents.py): unit tests for every piece above.
10. [demo/server.py](demo/server.py) and [demo/index.html](demo/index.html): interactive demo on top of the same training code.
