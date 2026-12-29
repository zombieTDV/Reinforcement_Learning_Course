# Lab 1 — Nền tảng Reinforcement Learning (`lab1_rl_foundations`)

- **Motivation/Background**: Build foundational intuition for the Agent–Environment loop, Markov Decision Processes (MDPs), state discretization, empirical transition/reward estimation, and Dynamic Programming on continuous/discrete Gymnasium tasks.
- **Purpose**: Track specification, implementation map, exercises, and analysis questions for Lab 1 ([docs/assignments/Lab1.pdf](../../docs/assignments/Lab1.pdf)).
- **Overview Pipeline**: Env Inspection (`CartPole-v1`, `MountainCar-v0`) → Random Agent (`200` episodes, `seed=42`) → CartPole MDP + State Discretization (`NB^4 + TERM`) + Model-Based MDP Estimation (`500,000` samples, no DP/VI) → Value Iteration & Policy Iteration vs. Random Agent (Phase 3 Study).
- **Detailed Plan**: §1 Objectives; §2 Environments & Dependencies; §3 Exercises; §4 Analysis Questions; §5 Folder Structure & Lab Layout; §6 Implementation & Reproduction.
- **References**: [Assignment](../../docs/assignments/Lab1.pdf), [requirements](docs/REQUIREMENT.md), [Q&A](docs/QUESTIONS.md), [definition](../../docs/DEFINE.md), [design](../../docs/DESIGN.md), [audit report](../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md), [reporting rules](../../agents/rules/RESULTS_REPORTING.md).
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-29T17:06:00+07:00

---

## 1. Objectives

- Understand the **Agent–Environment** interaction model.
- Work with **Gymnasium** environments (`CartPole-v1`, `MountainCar-v0`).
- Analyze **State – Action – Reward – Episode** dynamics.
- Implement a **Random Agent** baseline and plot its learning curve.
- Model CartPole as an **MDP** and discretize its continuous 4D state space into bins (`NB^4` states + absorbing `TERM`, e.g., `10^4 = 10,000` states).
- Estimate an empirical model ($\hat{P}(s' \mid s, a)$, $\hat{R}(s, a)$) from transitions, audit sample coverage & rollout accuracy without DP, and apply **Dynamic Programming** (**Value Iteration** & **Policy Iteration**).

---

## 2. Environments & Libraries

- **Libraries:** Gymnasium, NumPy, SciPy (CSR sparse matrices, KS & Wasserstein-1 statistics), and Matplotlib for experiments; PyYAML for configuration and PyTorch for portable Phase 3 checkpoints.
- **Environments:**
  - [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) has a four-dimensional continuous state, two discrete actions and a reward of `+1` per step, including the terminal step.
  - [MountainCar-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car/) has a two-dimensional continuous state, three discrete actions and a reward of `-1` per step, including the terminal step.

---

## 3. Practical Exercises

1. **Phase 1 — Setup, Environment Inspection & Random Agent (`CartPole-v1`, `MountainCar-v0`):**
   - Inspect `observation_space`, `action_space`, `reward`, and termination/truncation conditions (`terminated`, `truncated`).
   - Run a Random Agent for `200` episodes (`seed=42`, `window=20`) on each environment and plot learning curves.
2. **Phase 2 — CartPole MDP, State Discretization & Model-Based MDP Audit (No DP/VI):**
   - **Formulate MDP:** define $S, A, P, R, \gamma$ and absorbing terminal state `TERM = NB^4`.
   - **State Discretization:** bin each of the 4 state dimensions across `NB ∈ {4, 6, 8, 10, 14, 18}` and build the discrete state index table (`0 .. NB^4 - 1` + `TERM`).
   - **Model-Based MDP Estimation:** collect `500,000` transitions $(s, a, r, s', \text{terminated})$ and estimate CSR $\hat{P}(s' \mid s, a) = \text{count}(s, a, s') / \text{count}(s, a)$ and $\hat{R}(s, a)$; audit Q1 (Coverage vs $\lambda$) and Q2 (10k pure model rollouts vs 10k real episodes).
3. **Phase 3 — Dynamic Programming & Control Evaluation:**
   - Implement **Value Iteration** and **Policy Iteration** and compare DP policies vs. Random Agent on mean reward, convergence speed, and stability.

---

## 4. Required Analysis Questions

1. **Environment Inspection:** Observation dimensionality? Continuous vs. discrete state/action spaces? Reward calculation? Episode termination conditions?
2. **Random Agent:** What is the mean reward? Is there any upward trend? Does a random agent converge? Why is a learned policy necessary?
3. **MDP & Discretization:** Why is CartPole not a finite MDP and why can't DP be applied directly? What happens as the number of bins increases (accuracy vs. compute cost trade-off)?
4. **Empirical Model Estimation:** What is a sample? How many samples are needed for a good estimate? How accurate is the estimated transition/reward model?
5. **DP Comparison & Algorithm Nature:**
   - Which converges faster and which costs more compute: Value Iteration or Policy Iteration?
   - Does DP require an environment model and why must transition probabilities be estimated first?
   - Is DP feasible for very large state spaces (e.g. `100,000` states) or continuous environments?
   - What are the biggest strengths and weaknesses of model-based DP?

---

## 5. Folder Structure & Lab Layout

```text
labs/lab1_rl_foundations/
├── README.md                              # Tổng quan Lab 1, cấu trúc thư mục & lệnh tái lập
├── __init__.py
├── configs/                               # Cấu hình YAML cho 2 pipeline
│   ├── config_lab1_csr.yaml               # Config chuẩn cho core src/ & Phase 1–3 CSR DP
│   └── config_lab1.yaml                   # Config cho Phase 3 Study 3-seed
├── src/                                   # Code lõi chuẩn (7 file gọn, 1 file = 1 bước công thức)
│   ├── README.md                          # Cấu trúc script, đồ thị import & bản đồ công thức -> code
│   ├── mdp.py                             # Lớp MDP(P, R, gamma, terminal)
│   ├── discretizer.py                     # StateDiscretizer (4D obs -> 0..B^4-1 + TERM)
│   ├── empirical_model.py                 # TransitionSampler & EmpiricalModel (CSR P_hat, R_hat)
│   ├── dynamic_programming.py             # DPSolver, ValueIteration, PolicyIteration (iter & solve)
│   ├── agents.py                          # RandomAgent, PolicyAgent, play_episodes
│   ├── plots.py                           # Vẽ learning curve, hội tụ DP & so sánh DP vs Random
│   └── main.py                            # Lab1Pipeline CLI chạy xuyên suốt cả Lab 1
├── legacy/                                # Pipeline trước khi viết lại (tái lập đầy đủ số liệu báo cáo)
│   ├── demo/                              # 4 script demo HUD Pygame & basic_gym_pipeline.py
│   ├── phase1_random_baseline.py          # Phase 1: khảo sát env + Random 200 ep
│   ├── run_phase2_audit.py                # Phase 2: 500k mẫu + audit 6 mức bins (không DP/VI)
│   ├── run_phase3_dp.py                   # Phase 3 CSR: benchmark VI / PI-iter / PI-spsolve + RSS
│   └── run_lab1.py, run_study.py, ...     # Phase 3 Study 3-seed & module hỗ trợ
├── notebooks/                             # 2 notebook học & thuyết trình
│   ├── 01_lab1_foundations_walkthrough.ipynb  # Bản hoàn chỉnh gắn config, video & biểu đồ Phase 1–3
│   └── 02_lab1_basic_concepts.ipynb           # Bản cơ bản tối giản tự chạy từng bước để học hiểu
├── tests/                                 # Bộ kiểm thử unit, smoke & toàn vẹn artifact (6 file)
│   ├── test_core.py                       # Kiểm thử nhánh src/ mới
│   └── test_{foundations,demo_configs,phase2_audit,phase3_dp,pipeline}.py
├── docs/                                  # Toàn bộ báo cáo, slide, Q&A & infographic
│   ├── presentation/                      # Bộ trình chiếu (FINAL_REPORT_SLIDE.html, SLIDE_CONTENT.md, VIDEO_MASTER_PROMPT.md)
│   ├── reports/                           # Báo cáo tổng hợp (FINAL_REPORT.md, ANALYSIS_ANSWERS.md)
│   ├── phases/                            # Đặc tả & báo cáo từng Phase (01_LAB1_FOUNDATIONS.md, PHASE{1,2,3}_REPORT.md)
│   ├── infographic/                       # 5 bộ infographic (DP_FLOW, SAMPLE_OUTPUT, MDP_result, DP_OUTPUT, SCRIPT_DATA_FLOW)
│   ├── questions/                         # Ngân hàng câu hỏi vấn đáp 3 Phase (PHASE{1,2,3}_QUESTIONS.md)
│   ├── progress/                          # Trạng thái nghiệm thu (LAB1_STATUS.md)
│   ├── REQUIREMENT.md, INPUT_OUTPUT.md    # Đề bài, phân công & bản đồ Input -> Output
│   ├── SCRIPT_DATA_FLOW.md                # Sổ soi luồng biến (Debugger Watch) cho 7 file src/
│   └── LAB1_KNOWLEDGE.md, QUESTIONS.md, RL_QA_NOTES.md
└── experiments/                           # Kết quả, biểu đồ & video theo từng thí nghiệm (runs/, checkpoints/, *.npz bị .gitignore)
    ├── lab1_core/                         # Output của src/main.py (plots/ + results/summary.json)
    ├── random_baseline/                   # Phase 1: plots/, results/, media/ (5 video HUD)
    ├── phase2_model_audit/                # Phase 2: 6 mức bins nb_{4..18}, summary.csv, 2 biểu đồ Q1/Q2
    ├── phase3_dp/                         # Phase 3 CSR DP: nb_{10,14}, 10 biểu đồ, media/ (3 video inference)
    ├── lab1_foundations/                  # Phase 3 Study 3-seed (33 runs, 6 biểu đồ)
    └── example/                           # Thư mục mẫu khung thí nghiệm
```

- **[Core code & Script Structure](src/README.md)** (đọc phần này trước: cấu trúc script, đồ thị phụ thuộc & bản đồ công thức → code), [Data-Flow Trace](docs/SCRIPT_DATA_FLOW.md), [legacy code](legacy/) (pipeline cũ, tái lập số liệu báo cáo), [tests](tests/), [walkthrough notebook (bản hoàn chỉnh chuẩn)](notebooks/01_lab1_foundations_walkthrough.ipynb), [basic concepts notebook (bản cơ bản học hiểu)](notebooks/02_lab1_basic_concepts.ipynb), [Phase 1–3 CSR config](configs/config_lab1_csr.yaml), [Phase 3 study config](configs/config_lab1.yaml) and [design](docs/phases/01_LAB1_FOUNDATIONS.md).
- Reports & Presentation: [Requirements](docs/REQUIREMENT.md), [Minimum knowledge guide](docs/LAB1_KNOWLEDGE.md), [RL/MDP Q&A notes](docs/RL_QA_NOTES.md), [3-Phase oral Q&A bank](docs/questions/README.md), [Pipeline infographic & script](docs/infographic/DP_FLOW/CONTENT.md), [Phase 1 report](docs/phases/PHASE1_REPORT.md), [Phase 2 report](docs/phases/PHASE2_REPORT.md), [Phase 3 CSR DP report](docs/phases/PHASE3_REPORT.md), [Q&A](docs/QUESTIONS.md), [Final report (Markdown)](docs/reports/FINAL_REPORT.md), [Presentation slide deck](docs/presentation/FINAL_REPORT_SLIDE.html), [Assignment-order slide deck](docs/LAB1_SLIDE.html) ([PDF](docs/LAB1_SLIDE.pdf); edit `docs/slides/slides_content.py`, rebuild with `python -m labs.lab1_rl_foundations.docs.slides.build_slides`), [Slide script (14 slides)](docs/presentation/SLIDE_CONTENT.md), [Video master prompt](docs/presentation/VIDEO_MASTER_PROMPT.md), [Input/Output & artifact map](docs/INPUT_OUTPUT.md), [Phase 3 3-seed study answers](docs/reports/ANALYSIS_ANSWERS.md), [status](docs/progress/LAB1_STATUS.md), and [formal Phase 1–2 audit report](../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md).
- Result indices: [Phase 1 results & demo media index](experiments/random_baseline/results/README.md), [Phase 2 model audit results index](experiments/phase2_model_audit/results/README.md), [Phase 3 CSR DP results index](experiments/phase3_dp/results/README.md), and [Phase 3 study results index](experiments/lab1_foundations/results/README.md).

---

## 6. Implementation & Reproduction

Run all commands from the repository root after following [SETUP](../../SETUP.md):

```powershell
# Core: chạy cả lab, in công thức trước mỗi bước
python -m labs.lab1_rl_foundations.src.main

# --- Pipeline cũ trong legacy/ (số liệu nâng cao của báo cáo) ---
# Phase 1: Environment inspection + 200-episode Random Agent baseline (seed=42, window=20)
python -m labs.lab1_rl_foundations.legacy.phase1_random_baseline --env both --episodes 200 --seed 42 --window 20
# Interactive Pygame HUD demos (local desktop):
python -m labs.lab1_rl_foundations.legacy.demo_cartpole_hud
python -m labs.lab1_rl_foundations.legacy.demo_mountaincar_hud
# Configurable 3-mode HUD demos (default / relaxed / no_truncate):
python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_hud_config_terminate --mode all --episodes 3
python -m labs.lab1_rl_foundations.legacy.demo.demo_mountain_car_hud_config_terminate --mode all --episodes 3
# Phase 3 DP policy inference HUD demo (NB=10: Random vs VI vs PI-iter vs PI-spsolve):
python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy all --episodes 2
# DP winning >500 steps without truncation (seed=110 -> 2,061 steps):
python -m labs.lab1_rl_foundations.legacy.demo.demo_cartpole_dp_inference --policy vi --episodes 1 --seed 110 --no-truncate --pause 2.5

# Phase 2: 500k uniform Model-Based MDP audit across 6 NB grids & 5 sample budgets (no DP/VI)
python -m labs.lab1_rl_foundations.legacy.run_phase2_audit --sampling uniform --seed 42

# Phase 3 (CSR DP on Phase 2 empirical models): VI vs PI-iter vs PI-spsolve (NB in {10, 14})
python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins 10 14 --runs 3 --gamma 0.99 --eps 1e-6 --eps-eval 1e-7 --seed 42

# Phase 3 (3-seed study): VI vs PI vs Random on config_lab1.yaml
python -m labs.lab1_rl_foundations.legacy.run_lab1
python -m labs.lab1_rl_foundations.legacy.run_study

# Verification: Full smoke + Lab 1 unit & artifact integrity test suite
python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu" -v
```

- [phase1_random_baseline.py](legacy/phase1_random_baseline.py) publishes `experiments/random_baseline/results/phase1_summary.json` and two learning curve PNGs in `experiments/random_baseline/plots/` (alongside HUD demo screenshots and 5 MP4 demo videos in `experiments/random_baseline/media/`).
- [run_phase2_audit.py](legacy/run_phase2_audit.py) generates the gitignored `cartpole_500k.npz` + per-NB CSR `.npz` matrices and publishes tracked `summary.csv`, `coverage_grid.csv`, `.meta.json`, `.sha256`, `nb_*/metrics.json`, and 2 PNG plots under `experiments/phase2_model_audit/`.
- [run_phase3_dp.py](legacy/run_phase3_dp.py) reads read-only Phase 2 CSR matrices (`NB ∈ {10, 14}`), benchmarks `VI`, `PI-iter`, and `PI-spsolve` in isolated subprocesses with native OS Peak RSS (`psutil`), and publishes tracked JSON/CSV/PNG artifacts (plus gitignored `dp_solution.npz`) under `experiments/phase3_dp/`.
- [run_lab1.py](legacy/run_lab1.py) and [run_study.py](legacy/run_study.py) execute the Phase 3 3-seed DP study (`--resume` supported via portable PyTorch checkpoints).
