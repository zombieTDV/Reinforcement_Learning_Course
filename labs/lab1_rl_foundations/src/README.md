# Lab 1 — Bản đồ công thức → code

- **Motivation/Background**: Đọc công thức trước, rồi mở đúng một class để thấy công thức đó được tính thế nào.
- **Purpose**: Mỗi file trong `src/` là một bước của bài toán; đầu file ghi công thức, thân file chỉ thực hiện công thức đó.
- **Overview Pipeline**: MDP → rời rạc hóa → mẫu → $\hat P, \hat R$ → $V, Q$ → $\pi^*$ → chơi thật.
- **Detailed Plan**: §1 Mạch công thức; §2 Cách chạy; §3 Kết quả; §4 Quan hệ với `legacy/`.
- **References**: [REQUIREMENT.md](../docs/REQUIREMENT.md), [FINAL_REPORT_SLIDE.html](../docs/FINAL_REPORT_SLIDE.html), [test_core.py](../tests/test_core.py).
- **Created**: 2026-12-23
- **Last Updated**: 2026-12-23

---

## 1. Mạch công thức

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

## 2. Cách chạy

Từ thư mục gốc của repo:

```bash
python -m labs.lab1_rl_foundations.src.main                          # đầy đủ: 500,000 mẫu, 10 bins
python -m labs.lab1_rl_foundations.src.main --samples 20000 --bins 6 # chạy thử nhanh
python -m pytest labs/lab1_rl_foundations/tests/test_core.py
```

Tham số lấy từ [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml).

---

## 3. Kết quả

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

## 4. Quan hệ với `legacy/`

[legacy/](../legacy/) là code trước khi viết lại, giữ nguyên thuật toán. Nó vẫn cần để tái lập các phần nâng cao trong báo cáo: khảo sát 6 mức bins, so model với môi trường thật, đo RAM, study 3 seed và demo HUD. `src/` không import gì từ `legacy/`.
