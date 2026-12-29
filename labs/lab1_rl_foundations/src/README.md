# Lab 1 — Cấu trúc Script & Bản đồ Công thức → Code (`src/README.md`)

- **Motivation/Background**: Đọc nhanh kiến trúc module và đồ thị phụ thuộc của `src/` trước, rồi đối chiếu công thức với đúng một class để thấy thuật toán chạy ra sao.
- **Purpose**: Tài liệu hóa cấu trúc 7 script lõi trong `src/` (cây file, quan hệ import, API chính) và ánh xạ trực tiếp 1–1 từ công thức MDP/DP sang code.
- **Overview Pipeline**: MDP → rời rạc hóa → mẫu → $\hat P, \hat R$ → $V, Q$ → $\pi^*$ → chơi thật.
- **Detailed Plan**: §1 Cấu trúc Script & Quan hệ phụ thuộc; §2 Mạch công thức → code; §3 Cách chạy; §4 Kết quả; §5 Quan hệ với `legacy/`.
- **References**: [REQUIREMENT.md](../docs/REQUIREMENT.md), [SCRIPT_DATA_FLOW.md](../docs/SCRIPT_DATA_FLOW.md), [FINAL_REPORT_SLIDE.html](../docs/presentation/FINAL_REPORT_SLIDE.html), [test_core.py](../tests/test_core.py).
- **Created**: 2026-12-23T00:00:00+07:00
- **Last Updated**: 2026-12-29T13:50:33+07:00

---

## 1. Cấu trúc Script & Quan hệ phụ thuộc

### 1.1. Cây thư mục `src/`

```text
labs/lab1_rl_foundations/src/
├── README.md                  # Tài liệu này (cấu trúc script & bản đồ công thức)
├── __init__.py
├── mdp.py                     # Định nghĩa cấu trúc dữ liệu MDP(P, R, gamma, terminal)
├── discretizer.py             # Rời rạc hóa 4D continuous obs <-> discrete index (0..B^4-1, TERM)
├── empirical_model.py         # Thu mẫu chuyển trạng thái (TransitionSampler) & ước lượng CSR MDP (EmpiricalModel)
├── dynamic_programming.py     # Bộ giải DP offline: DPSolver, ValueIteration, PolicyIteration (iter & solve)
├── agents.py                  # Agent chơi thật: RandomAgent, PolicyAgent, describe_environment, play_episodes
├── plots.py                   # Vẽ biểu đồ kết quả (learning curve, hội tụ DP, so sánh DP vs Random)
└── main.py                    # Entrypoint CLI (Lab1Pipeline) ghép nối 6 module & xuất summary.json
```

### 1.2. Đồ thị phụ thuộc (Zero-Cycle DAG)

```mermaid
flowchart LR
    MDP["mdp.py (MDP)"]
    DISC["discretizer.py (StateDiscretizer)"]
    EMP["empirical_model.py (Sampler + EmpiricalModel)"]
    DP["dynamic_programming.py (VI + PI)"]
    AGT["agents.py (Random + PolicyAgent)"]
    PLT["plots.py (Matplotlib plots)"]
    MAIN["main.py (Lab1Pipeline CLI)"]

    DISC --> EMP
    MDP --> EMP
    MDP --> DP
    DISC --> AGT
    DP --> PLT
    MDP --> MAIN
    DISC --> MAIN
    EMP --> MAIN
    DP --> MAIN
    AGT --> MAIN
    PLT --> MAIN
```

### 1.3. Bảng thành phần từng Script

| File | Import nội bộ (`src/`) | Class / Hàm chính | Vai trò trong pipeline |
| :--- | :--- | :--- | :--- |
| [mdp.py](mdp.py) | *(độc lập)* | `MDP` (`n_states`, `n_actions`, `terminal`) | Lưu `P` (list ma trận thưa CSR), `R` (`|S|×|A|`) & kiểm tra bất biến `TERM` |
| [discretizer.py](discretizer.py) | *(độc lập)* | `StateDiscretizer` (`encode`, `decode`, `n_cells`, `n_states`) | Chia 4 chiều liên tục thành `B^4` ô + 1 ô `TERM` |
| [empirical_model.py](empirical_model.py) | `discretizer`, `mdp` | `Transitions`, `TransitionSampler.sample`, `EmpiricalModel.fit`, `.coverage` | Lấy `500k` mẫu đều → đếm tần suất ra $\hat{P}$ (CSR) & $\hat{R}$ |
| [dynamic_programming.py](dynamic_programming.py) | `mdp` | `Solution`, `DPSolver`, `ValueIteration`, `PolicyIteration` (`evaluate`, `improve`) | Tính `V*`, `Q*`, `π*` hoàn toàn offline bằng VI, PI-iter, PI-spsolve |
| [agents.py](agents.py) | `discretizer` | `Agent`, `RandomAgent`, `PolicyAgent`, `describe_environment`, `play_episodes` | Khảo sát env & cho agent chơi thật trên Gymnasium (`O(1)` lookup `π*`) |
| [plots.py](plots.py) | `dynamic_programming` | `plot_learning_curve`, `plot_convergence`, `plot_comparison` | Xuất 4 biểu đồ PNG vào `experiments/lab1_core/plots/` |
| [main.py](main.py) | Cả 6 module trên | `Lab1Pipeline` (`run_random_agent`, `build_mdp`, `solve`, `evaluate`), `main` | Đọc `config_lab1_csr.yaml`, chạy đủ pipeline & lưu `summary.json` |

> Muốn xem giá trị & `shape` thật của từng biến khi đi qua đủ 7 file (`bins=10`, `500k` mẫu, `seed=42`, ô `5595`), đọc thêm [SCRIPT_DATA_FLOW.md](../docs/SCRIPT_DATA_FLOW.md).

---

## 2. Mạch công thức → Code

Số trong ngoặc trùng với số ghi trong docstring và comment của code. Đọc file theo thứ tự từ trên xuống.

| Bước | Công thức | Code |
|---|---|---|
| Mục 4.1: phát biểu bài toán | (1) $\text{MDP} = (S, A, P, R, \gamma)$ <br> (2) $P(\text{TERM}\mid\text{TERM},a)=1,\ R(\text{TERM},a)=0$ | [mdp.py](mdp.py) `MDP` |
| Mục 4.2: làm $S$ hữu hạn | (3) $b_i = \lfloor \frac{o_i - low_i}{high_i - low_i} B \rfloor$ <br> (4) $s = b_0B^3 + b_1B^2 + b_2B + b_3$ <br> (5) $\lvert S\rvert = B^4 + 1$ | [discretizer.py](discretizer.py) `StateDiscretizer.encode` |
| Mục 4.3: tìm $P, R$ chưa biết | (6) $\hat P(s'\mid s,a) = \frac{N(s,a,s')}{N(s,a)}$ <br> (7) $\hat R(s,a) = \frac{\sum r}{N(s,a)}$ | [empirical_model.py](empirical_model.py) `TransitionSampler`, `EmpiricalModel.fit` |
| Mục 4.4: chấm điểm hành động | (8) $Q(s,a) = R(s,a) + \gamma\sum_{s'}P(s'\mid s,a)V(s')$ <br> (9) $\pi(s) = \arg\max_a Q(s,a)$ | [dynamic_programming.py](dynamic_programming.py) `DPSolver` |
| Value Iteration | (10) $V_{k+1}(s) = \max_a Q_k(s,a)$ | `ValueIteration.solve` |
| Policy Iteration | (11) $V(s) = R(s,\pi(s)) + \gamma\sum_{s'}P(s'\mid s,\pi(s))V(s')$ <br> (12) $\pi_{\text{mới}}(s) = \arg\max_a Q(s,a)$ | `PolicyIteration.evaluate`, `.improve` |
| Mục 3 và 4.5: chơi thật | (13) $a \sim \text{Uniform}(A)$; (14) $a = \pi^*(s)$ <br> (15) $G = \sum_t r_t$; (16) $\text{mean} = \frac1n\sum_i G_i$ | [agents.py](agents.py) `RandomAgent`, `PolicyAgent`, `play_episodes` |

[plots.py](plots.py) chỉ vẽ hình. [main.py](main.py) nối các bước lại và in công thức trước mỗi bước.

---

## 3. Cách chạy

Từ thư mục gốc của repo:

```bash
python -m labs.lab1_rl_foundations.src.main                          # đầy đủ: 500,000 mẫu, 10 bins
python -m labs.lab1_rl_foundations.src.main --samples 20000 --bins 6 # chạy thử nhanh
python -m pytest labs/lab1_rl_foundations/tests/test_core.py
```

Tham số lấy từ [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml).

---

## 4. Kết quả

Lần chạy mặc định (`seed = 42`), lưu tại [summary.json](../experiments/lab1_core/results/summary.json):

| Đại lượng | Giá trị |
|---|---|
| Độ phủ cặp $(s,a)$ | 100%, $N(s,a)$ nhỏ nhất là 9 |
| Value Iteration | 969 vòng |
| Policy Iteration (lặp) | 8 vòng, 4676 lần cập nhật $V$ |
| Policy Iteration (giải hệ) | 8 vòng |
| Ô 5595 | $Q(\text{trái}) = 26.03$, $Q(\text{phải}) = 47.68$, nên đẩy phải |
| Reward thật, 100 ván | DP $329.22 \pm 114.09$; Random $25.22 \pm 14.12$ |

Báo cáo ghi Random là 22.3 vì ở đó đo trên 10,000 ván; ở đây Random chơi đúng 100 ván với cùng seed như DP.

![Hội tụ của DP](../experiments/lab1_core/plots/dp_convergence.png)

![So sánh Random và DP](../experiments/lab1_core/plots/dp_vs_random.png)

---

## 5. Quan hệ với `legacy/`

[legacy/](../legacy/) là code trước khi viết lại, giữ nguyên thuật toán (`src/` hoàn toàn độc lập, không import gì từ `legacy/`). Các nhóm script chính trong `legacy/` phục vụ tái lập số liệu nâng cao trong báo cáo:

- **Phase 1 & Demo HUD:** `phase1_random_baseline.py`, `env_inspection.py`, `demo_cartpole_hud.py`, `demo_mountaincar_hud.py` và 4 script trong `legacy/demo/` (`basic_gym_pipeline.py`, cấu hình điều kiện dừng & `demo_cartpole_dp_inference.py`).
- **Phase 2 Model Audit:** `model_audit.py`, `audit_plots.py`, `run_phase2_audit.py` (khảo sát 6 mức `NB` × 5 mức mẫu, 10k rollout so sánh với môi trường thật).
- **Phase 3 CSR DP & Study 3-seed:** `phase3_dp_core.py`, `phase3_dp_plots.py`, `run_phase3_dp.py` (đo OS Peak RSS 3 subprocess) và bộ Study 3-seed (`config.py`, `discretized_mdp.py`, `dynamic_programming.py`, `random_agent.py`, `reporting.py`, `run_lab1.py`, `run_study.py`).
