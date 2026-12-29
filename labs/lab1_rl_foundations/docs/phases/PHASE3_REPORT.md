# Lab 1 · Phase 3 · Dynamic Programming (Value Iteration vs Policy Iteration)

- **Motivation/Background**: Phase 2 đã dựng và kiểm định mô hình MDP thực nghiệm $(\hat{P}, \hat{R})$ dạng ma trận thưa CSR từ `500,000` mẫu đồng đều cho `CartPole-v1` (tuyệt đối không chạy DP/VI). Bước tiếp theo là áp dụng trực tiếp các thuật toán Dynamic Programming dạng bảng lên đúng mô hình CSR đó (read-only) để tìm chính sách tối ưu $\pi^*$, đo tốc độ hội tụ, chi phí tài nguyên thật (gồm cả Peak RSS của C/SuperLU), và kiểm chứng hiệu năng trên `CartPole-v1` thật so với Random Agent.
- **Purpose**: Trình bày đầy đủ Mục 4.4 (Value Iteration, Policy Iteration lặp `PI-iter` và giải hệ trực tiếp `PI-spsolve`), Mục 4.5 (so sánh $\pi_{\text{DP}}$ với Random Agent trên `CartPole-v1` thật) và Mục 5 (5 câu hỏi phân tích bản chất DP) trên hai độ phân giải `NB ∈ {10, 14}` ($\gamma = 0.99, \varepsilon = 10^{-6}, \varepsilon_{\text{eval}} = 10^{-7}, \text{seed} = 42$) mà không chỉnh sửa bất kỳ file/artifact nào của Phase 1 & Phase 2.
- **Overview Pipeline**: Cổng kiểm chứng Step 0 Toy MDP 2-state → nạp read-only Phase 2 `nb_{10,14}` CSR qua [phase3_dp_core.py](../../legacy/phase3_dp_core.py) → chạy `VI`, `PI-iter`, `PI-spsolve` qua `3` subprocess độc lập/phương pháp trong [run_phase3_dp.py](../../legacy/run_phase3_dp.py) → đánh giá `100` episodes thật vs `10,000` episodes Random → xuất CSV/JSON/PNG và `dp_solution.npz` vào [experiments/phase3_dp/](../../experiments/phase3_dp/results/README.md).
- **Detailed Plan**: §1 Mục tiêu; §2 Input / Output / Artifact; §3 Step 0 Toy MDP 2 State; §4 Nạp Model Phase 2; §5 Value Iteration & Ví dụ State `5595`; §6 Policy Iteration & Kiểm tra chéo; §7 So sánh 5W1H & Trả lời Q1, Q2; §8 Đánh giá trên môi trường thật (Mục 4.5); §9 So sánh `NB = 10` vs `NB = 14`; §10 Mục 5 — 5 câu phân tích bản chất; §11 Giới hạn & Bảng tự kiểm; §12 Tái lập.
- **References**: [Lab1.pdf](../../../../docs/assignments/Lab1.pdf), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE1_REPORT.md](PHASE1_REPORT.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [QUESTIONS.md](../QUESTIONS.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [phase3_dp_core.py](../../legacy/phase3_dp_core.py), [phase3_dp_plots.py](../../legacy/phase3_dp_plots.py), [run_phase3_dp.py](../../legacy/run_phase3_dp.py), [test_phase3_dp.py](../../tests/test_phase3_dp.py), [phase3_dp/results/README.md](../../experiments/phase3_dp/results/README.md), [RESULTS_REPORTING.md](../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T10:50:00+07:00
- **Last Updated**: 2026-12-21T10:50:00+07:00

`[STATUS: COMPLETED]`

---

## Table of Contents

- [1. Mục tiêu](#1-mục-tiêu)
- [2. Input / Output / Artifact](#2-input--output--artifact)
- [3. Step 0 — Kiểm chứng Toy MDP 2 State (Ví dụ trực quan cho sinh viên)](#3-step-0--kiểm-chứng-toy-mdp-2-state-ví-dụ-trực-quan-cho-sinh-viên)
- [4. Nạp Model Phase 2 (Step 1)](#4-nạp-model-phase-2-step-1)
- [5. Value Iteration (Step 2) & Ví dụ thật trên State `5595`](#5-value-iteration-step-2--ví-dụ-thật-trên-state-5595)
- [6. Policy Iteration (Step 3) & Kiểm tra chéo (Step 4)](#6-policy-iteration-step-3--kiểm-tra-chéo-step-4)
- [7. So sánh & Trả lời Q1, Q2 (Step 5)](#7-so-sánh--trả-lời-q1-q2-step-5)
- [8. Đánh giá trên môi trường thật — Mục 4.5 (Step 6)](#8-đánh-giá-trên-môi-trường-thật--mục-45-step-6)
- [9. So sánh `NB = 10` vs `NB = 14` (Step 7)](#9-so-sánh-nb--10-vs-nb--14-step-7)
- [10. Mục 5 — Trả lời 5 câu hỏi phân tích bản chất (Step 8)](#10-mục-5--trả-lời-5-câu-hỏi-phân-tích-bản-chất-step-8)
- [11. Giới hạn & Bảng tự kiểm Tiêu chí hoàn thành](#11-giới-hạn--bảng-tự-kiểm-tiêu-chí-hoàn-thành)
- [12. Tái lập (Reproducibility)](#12-tái-lập-reproducibility)

---

> **Đề bài:** [`REQUIREMENT.md`](../REQUIREMENT.md) · **Tiếp nối:** [`PHASE1_REPORT.md`](PHASE1_REPORT.md), [`PHASE2_REPORT.md`](PHASE2_REPORT.md) · **Phạm vi:** Mục 4.4 (Value Iteration & Policy Iteration trên mô hình $\hat{P}, \hat{R}$ của Phase 2), Mục 4.5 (Đánh giá trên `CartPole-v1` thật so với Random Agent), và Mục 5 (5 câu phân tích bản chất). **Không chỉnh sửa bất kỳ file/artifact nào của Phase 1 & Phase 2.**

---

## 1. Mục tiêu

Áp dụng **Dynamic Programming (DP)** — gồm **Value Iteration (VI)** và **Policy Iteration (PI)** với 2 biến thể Policy Evaluation (**lặp `PI-iter`** và **giải hệ tuyến tính trực tiếp `PI-spsolve`**) — lên mô hình MDP thực nghiệm $(\hat{P}, \hat{R})$ đã xây ở Phase 2 cho `NB ∈ {10, 14}` ($\gamma = 0.99, \varepsilon = 10^{-6}, \text{seed} = 42$), từ đó trả lời bằng số đo thực nghiệm:
- **Q1:** Phương pháp nào **hội tụ nhanh hơn** (theo vòng ngoài, tổng sweep, và thời gian wall-clock)?
- **Q2:** Phương pháp nào **tốn tài nguyên hơn** (Peak RSS RAM gồm cả bộ nhớ C/SuperLU và chi phí mỗi vòng)?
- **Mục 4.5 & Mục 5:** Chính sách $\pi_{\text{DP}}$ chơi trên `CartPole-v1` thật mạnh hơn Random Agent bao nhiêu, trade-off giữa `NB = 10` và `NB = 14` ra sao, và giới hạn cốt lõi của Model-Based DP là gì?

---

## 2. Input / Output / Artifact

| Nhóm | Đường dẫn | Vai trò |
| :--- | :--- | :--- |
| **Input (Read-only Phase 2)** | [`experiments/phase2_model_audit/results/nb_10/`](../../experiments/phase2_model_audit/results/nb_10/metrics.json), [`nb_14/`](../../experiments/phase2_model_audit/results/nb_14/metrics.json) | `counts_a0.npz`, `counts_a1.npz`, `n_sa.npz`, `metrics.json` (hàng = $s$, cột = $s'$, `TERM = NB⁴`) |
| **Core tái sử dụng** | [`legacy/model_audit.py`](../../legacy/model_audit.py) | `StateDiscretizer` & `CARTPOLE_AUDIT_BOUNDS` giải mã 4D `(x, ẋ, θ, θ̇)` đúng thứ tự Phase 2 (không viết lại) |
| **Code Phase 3** | [`legacy/phase3_dp_core.py`](../../legacy/phase3_dp_core.py), [`legacy/phase3_dp_plots.py`](../../legacy/phase3_dp_plots.py), [`legacy/run_phase3_dp.py`](../../legacy/run_phase3_dp.py) | Bộ giải VI / PI-iter / PI-spsolve, subprocess đo Peak RSS, `RunLogger`, 4 biểu đồ + histogram chẩn đoán |
| **Unit Tests** | [`tests/test_phase3_dp.py`](../../tests/test_phase3_dp.py) | Kiểm chứng tổng hàng $P = 1$, `TERM` self-loop, Toy MDP, cross-check, liên kết & artifact Phase 3 |
| **Output `NB = 10`** | [`experiments/phase3_dp/results/nb_10/metrics.json`](../../experiments/phase3_dp/results/nb_10/metrics.json), [`plots/nb_10/`](../../experiments/phase3_dp/plots/nb_10/convergence.png) | `convergence.csv`, `metrics.json`, `eval_vs_random.csv`, `dp_solution.npz` (gitignored), 4 ảnh PNG + `visited_nsa_hist.png` |
| **Output `NB = 14`** | [`experiments/phase3_dp/results/nb_14/metrics.json`](../../experiments/phase3_dp/results/nb_14/metrics.json), [`plots/nb_14/`](../../experiments/phase3_dp/plots/nb_14/convergence.png) | Bộ artifact & 5 ảnh PNG tương tự cho `NB = 14` |
| **Tổng hợp & Toy** | [`toy_mdp_summary.json`](../../experiments/phase3_dp/results/toy_mdp_summary.json), [`summary.json`](../../experiments/phase3_dp/results/summary.json), [`results/README.md`](../../experiments/phase3_dp/results/README.md) | Bảng trace Step 0 Toy MDP, chỉ mục 5W1H và siêu dữ liệu môi trường chạy |

---

## 3. Step 0 — Kiểm chứng Toy MDP 2 State (Ví dụ trực quan cho sinh viên)

**Câu chuyện:** Trước khi chạy trên hàng chục nghìn state của `CartPole-v1`, ta kiểm chứng bộ giải trên một MDP siêu nhỏ gồm `2` state thường ($S_1, S_2$) và `1` state hấp thụ `TERM`, với $R = +1$ ở $S_1, S_2$ ($R = 0$ ở `TERM`), $\gamma = 0.9$, $\varepsilon = 10^{-6}$:
- Tại $S_1$: $a_0 \to 50\%\,S_1, 50\%\,S_2$; $a_1 \to 100\%\,S_2$.
- Tại $S_2$: $a_0 \to 100\%\,\text{TERM}$; $a_1 \to 50\%\,S_1, 50\%\,\text{TERM}$.

Giải tay hệ Bellman cho chính sách tối ưu $\pi^* = (a_0, a_1)$:
$$V_1^* = 1 + 0.9(0.5 V_1^* + 0.5 V_2^*), \quad V_2^* = 1 + 0.9(0.5 V_1^*) \implies V^* = \left(\frac{580}{139},\; \frac{400}{139}\right) \approx (\mathbf{4.1727},\; \mathbf{2.8777}).$$

**Con số (bảng tiến hóa VI từng sweep vs PI từng vòng):**

| Value Iteration (`46` sweeps, cập nhật rẻ từng bước) | | | | | Policy Iteration (`2` vòng ngoài, giải đúng $V^\pi$ mỗi vòng) | | | | |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sweep** | $V(S_1)$ | $V(S_2)$ | $\max\|\Delta V\|$ | $\pi$ | **Vòng ngoài** | $\pi$ đầu vòng | $V^\pi(S_1)$ | $V^\pi(S_2)$ | $\pi$ sau cải thiện (`đổi`) |
| `1` | `1.0000` | `1.0000` | `1.0000` | `(a0, a0)` | `1` | `(a0, a0)` | `2.6364` | `1.0000` | `(a0, a1)` (`1` state) |
| `2` | `1.9000` | `1.4500` | `0.9000` | `(a0, a1)` | `2` | `(a0, a1)` | `4.1727` | `2.8777` | `(a0, a1)` (`0` — **Dừng!**) |
| `3` | `2.5075` | `1.8550` | `0.6075` | `(a0, a1)` | | | | | |
| `5` | `3.2912` | `2.3334` | `0.3281` | `(a0, a1)` | **Tổng kết** | **VI** | **PI-iter** | **PI-spsolve** | **Nghiệm giải tích** |
| `10` | `3.9923` | `2.7662` | `0.0673` | `(a0, a1)` | $V^*(S_1)$ | `4.172660` | `4.172660` | `4.172662` | `4.172662` |
| `20` | `4.1651` | `2.8730` | `2.82e-3` | `(a0, a1)` | $V^*(S_2)$ | `2.877697` | `2.877696` | `2.877698` | `2.877698` |
| `46` | **`4.1727`** | **`2.8777`** | `7.37e-7` | **`(a0, a1)`** | Sweeps | `46` | `2` vòng (`63` sw) | `2` vòng (`2` solves) | — |

**Câu trả lời:** Cả 3 bộ giải (`VI`, `PI-iter`, `PI-spsolve`) đều khớp nghiệm giải tích $(4.1727, 2.8777)$ và $\pi^* = (a_0, a_1)$ (sai số $\le 2.32 \times 10^{-6}$, `PI-spsolve` đạt độ chính xác máy `4.44e-16`). Bảng này cho thấy ngay trực giác quan trọng nhất của DP: **VI tốn nhiều sweep nhỏ rẻ tiền** (mất `46` lần quét mới tiến sát $V^*$), còn **PI nhảy thẳng vào chính sách tối ưu chỉ sau `2` vòng** nhưng mỗi vòng phải trả chi phí giải toàn bộ Policy Evaluation!

---

## 4. Nạp Model Phase 2 (Step 1)

**Câu chuyện:** Từ các bảng đếm thưa `counts_a0.npz`, `counts_a1.npz` và `n_sa.npz` của Phase 2 (read-only), ta dựng mô hình chuẩn hóa cho DP:
- Với mọi cặp đã thăm ($n(s, a) > 0$): $P_a[s, :] = \text{counts}_a[s, :] / n(s, a)$ (CSR `float64`), $\hat{R}(s, a) = 1.0$.
- Trạng thái hấp thụ `TERM = NB⁴`: self-loop $P_a[\text{TERM}, \text{TERM}] = 1.0$, $R[\text{TERM}, :] = 0.0 \implies V(\text{TERM}) = 0$.
- **Xử lý bảo thủ cặp chưa thăm ($n(s, a) = 0$, xuất hiện ở `NB = 14`):** Gán chuyển trực tiếp sang `TERM` với xác suất `1.0` và $R(s, a) = 0.0$. Cách làm này đảm bảo tổng **mọi hàng** của $P_0, P_1, P_\pi$ đều bằng đúng `1.0` (ma trận $I - \gamma P_\pi$ khả nghịch chặt) và ngăn DP ảo tưởng gán giá trị cao cho vùng chưa có dữ liệu.

**Con số:**

| Model | $S = NB^4$ | Kích thước ($S+1$) | Tổng `nnz` ($P_0 + P_1$) | Cặp $(s, a)$ chưa thăm ($n=0$) | Tỉ lệ bị ảnh hưởng | Kiểm tra $\sum_{s'} P(s'\|s,a) = 1$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NB = 10`** | `10,000` | `10,001` | `134,006` | `0 / 20,000` | **`0.000%`** | PASS (`atol = 1e-12`) |
| **`NB = 14`** | `38,416` | `38,417` | `297,154` | `110 / 76,832` | **`0.143%`** | PASS (`atol = 1e-12`) |

**Câu trả lời:** Mô hình `NB = 10` không có cặp trống nào (`0.000%`), còn `NB = 14` chỉ có `110` cặp (`0.143%`) chịu quy ước bảo thủ sang `TERM`; cả hai đều vượt qua kiểm tra chuẩn hóa hàng và hấp thụ `TERM`.

---

## 5. Value Iteration (Step 2) & Ví dụ thật trên State `5595`

**Câu chuyện:** Value Iteration lặp trực tiếp phương trình Bellman Optimality trên toàn bộ không gian trạng thái:
$$Q_k(s, a) = \hat{R}(s, a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a)\, V_{k-1}(s'), \qquad V_k(s) = \max_{a \in \{0, 1\}} Q_k(s, a),$$
dừng khi $\max_s |V_k(s) - V_{k-1}(s)| < \varepsilon = 10^{-6}$, sau đó rút $\pi_{VI}(s) = \arg\max_a Q(s, a)$.

**Con số:**
- Trên **`NB = 10`**: VI hội tụ sau **`969` sweeps** (`0.905 ± 0.051s`), $\max V = 82.9095$ (`0.00%` state $\ge 99$), $\text{mean } V = 45.8482$.
- Trên **`NB = 14`**: VI hội tụ sau **`1,376` sweeps** (`4.240 ± 0.442s`), $\max V = 99.9999$ (`21.98%` state $\ge 99$), $\text{mean } V = 63.0275$.

### Ví dụ thật cho sinh viên: Phân tích $Q(5595, a)$ tại `NB = 10`

State `5595` ứng với bộ 4 bin `(5, 5, 9, 5)` — tức xe gần tâm ($x \in [0, 0.48)$, $\dot{x} \in [0, 0.6)$), **gậy đang nghiêng rất sát biên phải** ($\theta \in [+9.6^\circ, +12^\circ]$) và **vẫn đang đổ sang phải** ($\dot{\theta} \in [0, +0.6]\text{ rad/s}$). Ta tính trực tiếp $Q(5595, a) = 1 + 0.99 \sum_{s'} \hat{P}(s' \mid 5595, a)\, V_{VI}(s')$ từ vector $V_{VI}$ đã giải:

| Hành động $a$ | Số mẫu Phase 2 | Phân phối chuyển $\hat{P}(s' \mid 5595, a)$ và giá trị $V_{VI}(s')$ của từng trạng thái đích | $\mathbb{E}[V(s')]$ | **$Q(5595, a)$** |
| :---: | :---: | :--- | :---: | :---: |
| **`a = 0` (Đẩy trái)** | `24` | `33.3%`→`5596` ($V=16.73$, $\dot{\theta}$ tăng mạnh) · `20.8%`→`5595` ($V=47.68$) · **`20.8%`→`TERM` ($V=0$)** · `12.5%`→`5495` ($V=54.92$) · `12.5%`→`5496` ($V=23.26$) | `25.2838` | **`26.0310`** |
| **`a = 1` (Đẩy phải)** | `21` | **`23.8%`→`5594` ($V=78.24$, đảo chiều $\dot{\theta}<0$)** · `23.8%`→`5695` ($V=56.89$) · `23.8%`→`5595` ($V=47.68$) · `23.8%`→`TERM` ($V=0$) · `4.8%`→`5694` ($V=76.21$) | `47.1548` | **`47.6832`** |

**Câu trả lời:** Chọn $a = 0$ (đẩy xe ngược hướng đổ) khiến xe có `20.8%` rơi ngay vào `TERM` và tới `45.8%` nhảy vào các bin tốc độ đổ cao (`5596`, `5496` có $V$ rất thấp `16.7`–`23.3`), kéo $Q(5595, 0)$ tụt xuống chỉ còn **`26.03`**. Ngược lại, đẩy xe sang phải ($a = 1$) đón dưới gậy tạo ra `28.6%` xác suất đảo chiều vận tốc góc sang vùng an toàn (`5594`, `5694` có $V \approx 76$–`78`), nâng $Q(5595, 1)$ lên **`47.68`** (chênh lệch $\Delta Q = \mathbf{21.65}$). Vì thế $\pi^*(5595) = \mathbf{1}$ — DP tự học được phản xạ vật lý né $a = 0$ hoàn toàn từ bảng đếm xác suất!

---

## 6. Policy Iteration (Step 3) & Kiểm tra chéo (Step 4)

**Câu chuyện:** Policy Iteration khởi tạo $\pi_0 \equiv a_0$ (toàn bộ đẩy trái) và luân phiên:
1. **Policy Evaluation:** tính $V^{\pi_k}$ bằng 1 trong 2 cách:
   - **`PI-iter` (lặp, warm-start):** lặp $V \leftarrow R_{\pi_k} + \gamma P_{\pi_k} V$ đến $\max|\Delta V| < \varepsilon_{\text{eval}}$.
   - **`PI-spsolve` (trực tiếp):** giải hệ tuyến tính thưa $(I - \gamma P_{\pi_k})\, V^{\pi_k} = R_{\pi_k}$ bằng `scipy.sparse.linalg.spsolve` (SuperLU).
2. **Policy Improvement:** $\pi_{k+1}(s) = \arg\max_a Q^{\pi_k}(s, a)$ (giữ nguyên action cũ nếu hòa trong sai số `1e-12`), dừng khi `0` state đổi action.

> [!NOTE]
> **Phát hiện số học khi kiểm tra chéo $\max|V_{\text{iter}} - V_{\text{direct}}| < 10^{-5}$:** Theo định lý điểm bất động Banach với hệ số chiết khấu $\gamma = 0.99$, nếu dừng Policy Evaluation lặp ở $\max|\Delta V| < 10^{-6}$, sai số còn lại so với nghiệm đúng $V^\pi$ bị khuếch đại tới $\frac{\gamma}{1 - \gamma} \varepsilon = 99 \times 10^{-6}$. Thực nghiệm đo thử trên `NB = 10` ở $\varepsilon_{\text{eval}} = 10^{-6}$ cho đúng `max|V_iter - V_direct| = 6.62e-5` (vượt ngưỡng `1e-5`). Do đó, ta đặt $\varepsilon_{\text{eval}} = 10^{-7}$ cho `PI-iter` để bảo chứng toán học $\|V_k - V^\pi\|_\infty \le 99 \times 10^{-7} = 9.9 \times 10^{-6} < 10^{-5}$ *(trên `NB = 10`, `PI-iter` tăng nhẹ từ `3,767` sweep / `0.876s` lên `4,676` sweep / `1.015s`, vẫn giữ nguyên 8 vòng ngoài và 100% policy)*.

**Con số — Diễn biến từng vòng ngoài của PI trên `NB = 10`:**

| Vòng ngoài $k$ | Số state đổi $\pi$ | `PI-iter` inner sweeps (tích lũy) | `PI-spsolve` thời gian tích lũy | $\max\|\Delta V\|$ giữa 2 vòng | $V_{\max}$ | $V_{\text{mean}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `6,699` | `63` (`63`) | `0.822s` | `16.2400` | `16.2400` | `7.6717` |
| `2` | `3,036` | `379` (`442`) | `1.882s` | `27.3143` | `34.9710` | `19.4585` |
| `3` | `1,468` | `638` (`1,080`) | `3.261s` | `29.4078` | `55.5014` | `31.6866` |
| `4` | `499` | `913` (`1,993`) | `4.472s` | `24.4367` | `74.9213` | `41.8908` |
| `5` | `103` | `947` (`2,940`) | `5.920s` | `9.7780` | `81.7447` | `45.3997` |
| `6` | `18` | `818` (`3,758`) | `7.253s` | `2.7126` | `82.8625` | `45.8257` |
| `7` | `2` | `617` (`4,375`) | `8.604s` | `0.4547` | `82.9094` | `45.8480` |
| `8` | **`0` (Dừng)** | `301` (**`4,676`**) | **`9.722s`** | `0.0133` | **`82.9095`** | **`45.8483`** |

**Con số — Bảng Kiểm tra chéo (Step 4):**

| Đại lượng kiểm tra chéo | `NB = 10` (`S = 10,000`) | `NB = 14` (`S = 38,416`) | Đánh giá |
| :--- | :---: | :---: | :--- |
| $\max\|V_{\text{iter}} - V_{\text{direct}}\|$ | **`6.64e-6`** | **`1.96e-6`** | Đạt chặt `< 1e-5` trên cả 2 NB |
| $\max\|V_{VI} - V_{\text{direct}}\|$ | `6.79e-5` | `9.86e-5` | Đúng cận $\frac{\gamma}{1-\gamma}\varepsilon_{VI} = 9.9\times 10^{-5}$ |
| `%` state cùng action: $\pi_{VI}$ vs $\pi_{\text{direct}}$ | **`100.000%`** (`0` khác) | **`99.969%`** (`12` khác) | Xem giải thích bên dưới |
| `%` state cùng action: $\pi_{\text{iter}}$ vs $\pi_{\text{direct}}$ | **`100.000%`** (`0` khác) | **`100.000%`** (`0` khác) | Khớp tuyệt đối |
| $\max\|Q^*(s,1) - Q^*(s,0)\|$ trên các state khác nhau | `0.0` | **`2.22e-16`** | Hòa tuyệt đối ở cấp float64 ULP |

**Câu trả lời:** Cả `VI`, `PI-iter`, và `PI-spsolve` hội tụ về cùng một nghiệm tối ưu duy nhất. Riêng `12 / 38,416` state (`0.031%`) khác action giữa $\pi_{VI}$ và $\pi_{\text{direct}}$ ở `NB = 14` đều là các state sát biên sắp rơi `TERM` ($V^* = 1.99 = 1 + 0.99 \times 1$) có **hòa tuyệt đối giá trị $Q$** (`|Q1 - Q0| ≤ 2.22e-16` — đúng 1 ULP dấu phẩy động), nên quy tắc chọn khi hòa (`argmax` vs giữ action cũ) chọn khác nhau nhưng không làm thay đổi giá trị $V^*$ hay kết quả chơi thật (`325.32 ± 119.64` giống nhau đến từng chữ số).

---

## 7. So sánh & Trả lời Q1, Q2 (Step 5)

> **5W1H — Phase 3 Dynamic Programming Benchmark (`VI` vs `PI-iter` vs `PI-spsolve`, `NB ∈ {10, 14}`, `seed = 42`)**
> - **What**: Số vòng ngoài, tổng sweep tích lũy, thời gian chạy wall-clock (`mean ± std`, `3` runs độc lập), Peak RSS RAM (`+Δ` bộ giải, đo cả native C/SuperLU), chi phí/vòng ngoài và chi phí/sweep.
> - **Why**: Trả lời định lượng Mục 4.4 — Q1 (phương pháp nào hội tụ nhanh hơn) và Q2 (phương pháp nào tốn tài nguyên hơn).
> - **When**: Đo ngày `2026-12-15` trên mô hình CSR Phase 2 (`SHA-256 ba5e0a7e...`, `γ = 0.99`, `ε = 1e-6`, `ε_eval = 1e-7`), đồng bộ vào repo học phần ngày `2026-12-21T10:50:00+07:00`.
> - **Where**: [nb_10/metrics.json](../../experiments/phase3_dp/results/nb_10/metrics.json), [nb_14/metrics.json](../../experiments/phase3_dp/results/nb_14/metrics.json), [convergence.png](../../experiments/phase3_dp/plots/nb_10/convergence.png), [resources.png](../../experiments/phase3_dp/plots/nb_10/resources.png); CPU Windows (`Python 3.13.14`, `scipy==1.18.0`, `psutil==7.2.2`).
> - **Who**: Huy (nhóm Lab 1) — phục vụ báo cáo Phase 3 và đánh giá học phần.
> - **How**: Mỗi phương pháp chạy `3` lần trong `3` subprocess Python cô lập bằng [run_phase3_dp.py](../../legacy/run_phase3_dp.py), đo wall-clock qua `time.perf_counter()` và Peak RSS qua `psutil.Process().memory_info().peak_wset` (tránh điểm mù của `tracemalloc` với bộ nhớ C/SuperLU).

**Câu chuyện:** Để đo công bằng cả tốc độ lẫn bộ nhớ thật (lưu ý `tracemalloc` chỉ thấy object Python và **bỏ sót hoàn toàn bộ nhớ C/SuperLU bên trong `spsolve`**), mỗi phương pháp được chạy **3 lần độc lập trong các subprocess Python riêng biệt**, đo wall-clock bằng `time.perf_counter()` và Peak RSS bằng `psutil.Process().memory_info().peak_wset` của hệ điều hành.

**Con số — Bảng so sánh chi tiết trên `NB = 10` (`S = 10,000`, `nnz = 134,006`):**

| Phương pháp | Vòng ngoài | Tổng sweep | Wall-clock (`mean ± std`, 3 runs) | Peak RSS (`+Δ` vượt baseline) | Chi phí / vòng ngoài | Chi phí / sweep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VI`** ($\varepsilon = 10^{-6}$) | `969` | `969` | **`0.905 ± 0.051s`** | **`126.1 MB`** (`+0.2 MB`) | `0.934 ms` | `0.934 ms` |
| **`PI-iter`** ($\varepsilon_{\text{eval}} = 10^{-7}$) | **`8`** | `4,676` | `1.015 ± 0.036s` | `129.4 MB` (`+3.7 MB`) | `126.9 ms` | **`0.217 ms`** |
| **`PI-spsolve`** (SuperLU) | **`8`** | `8` solves | `10.099 ± 0.365s` | **`227.3 MB`** (`+101.6 MB`) | **`1,262.4 ms`** | `1,262.4 ms` |

*(Đối chiếu nhanh trên **`NB = 14`**, `S = 38,416`: `VI` mất **`4.240 ± 0.442s`**, `132.9 MB (+6.2 MB)`; `PI-iter` mất `6.310 ± 0.066s`, `140.4 MB (+13.1 MB)`; còn `PI-spsolve` vọt lên **`120.201 ± 11.126s`**, **`516.5 MB (+389.0 MB)`** — xem chi tiết ở Mục 9.)*

![Q1: Tốc độ hội tụ max|ΔV| theo tổng sweep tích lũy (NB = 10)](../../experiments/phase3_dp/plots/nb_10/convergence.png)

![Q2: So sánh thời gian chạy và Peak RSS RAM theo phương pháp (NB = 10)](../../experiments/phase3_dp/plots/nb_10/resources.png)

### Trả lời Q1: Phương pháp nào hội tụ nhanh hơn?
- **Theo số vòng ngoài (outer iterations):** **`PI`** (`PI-iter` và `PI-spsolve`) áp đảo hoàn toàn — chỉ cần **`8` vòng** ở `NB = 10` (`11` vòng ở `NB = 14`), ít hơn `VI` hơn **`120×`** (`969` vòng ở `NB = 10`, `1,376` vòng ở `NB = 14`).
- **Theo tổng số sweep tích lũy:** **`VI` ít sweep hơn `PI-iter` tới `4.8×`–`7.1×`** (`969` vs `4,676` ở `NB = 10`; `1,376` vs `9,774` ở `NB = 14`) vì `PI-iter` phải chạy đầy đủ một chu kỳ răng cưa Policy Evaluation (hàng trăm sweep) sau mỗi lần đổi policy (nhìn rõ trên đồ thị `convergence.png`).
- **Theo thời gian thực tế (wall-clock — thước đo quyết định):** **`VI` nhanh nhất** (`0.905s` ở `NB = 10`, `4.240s` ở `NB = 14`), bám rất sát là **`PI-iter`** (`1.015s` và `6.310s` — dù `PI-iter` gấp `4.8×` số sweep nhưng mỗi sweep chỉ nhân **1 ma trận `P_π`** với nửa số phần tử khác 0 nên rẻ hơn `4.3×` so với 1 sweep `VI` nhân cả `P_0, P_1` + `max`). **`PI-spsolve` chậm nhất**: tốn `10.10s` (**chậm hơn `VI` `11.2×`** ở `NB = 10`) và `120.20s` (**chậm hơn `VI` `28.3×`** ở `NB = 14`)!

### Trả lời Q2: Phương pháp nào tốn tài nguyên hơn?
- **`PI-spsolve` tốn tài nguyên vượt trội ở cả 2 mặt (RAM và chi phí/vòng):**
  - **Peak RSS RAM:** Tại `NB = 10`, `PI-spsolve` vọt lên **`227.3 MB`** (`+101.6 MB` bộ nhớ SuperLU), gấp **`27×` mức tăng RAM của `PI-iter`** (`+3.7 MB`) và hơn **`400×` của `VI`** (`+0.2 MB`). Lên `NB = 14`, khoảng cách này bùng nổ lên **`516.5 MB`** (`+389.0 MB` cho riêng bộ giải) so với `132.9 MB` (`+6.2 MB`) của `VI` và `140.4 MB` (`+13.1 MB`) của `PI-iter`.
  - **Chi phí mỗi vòng ngoài:** `1.262s/vòng` (`NB = 10`) và `10.927s/vòng` (`NB = 14`), cao hơn `VI` hơn **`1,350×`–`3,500×`/bước**! Nguyên nhân cốt lõi là hiện tượng **LU fill-in**: khi phân rã $L U = I - \gamma P_\pi$ trên đồ thị chuyển trạng thái 4 chiều `(x, ẋ, θ, θ̇)`, các nhân tử $L, U$ dày đặc hơn ma trận $P_\pi$ gốc rất nhiều lần, vừa ăn RAM theo cấp số siêu tuyến tính vừa tốn thời gian nhân chia dày đặc.

---

## 8. Đánh giá trên môi trường thật — Mục 4.5 (Step 6)

> **5W1H — Đánh giá chính sách $\pi_{\text{DP}}$ trên `CartPole-v1` thật so với Random Agent (`seed = 42`)**
> - **What**: Return `mean ± std`, `min / median / max`, tỉ lệ đạt trần `500` bước, tốc độ hội tụ, độ ổn định (`CV = std/mean`), phân loại nguyên nhân dừng (`đổ gậy` vs `trôi |x| ≥ 2.4`), và mật độ mẫu Phase 2 `n(s,a)` tại các ô ghé qua.
> - **Why**: Kiểm chứng Mục 4.5 — chứng minh giá trị thực tế của chính sách học bằng DP trên mô hình xấp xỉ so với Random Agent.
> - **When**: Đo trên `100` episodes thật (`seed = 42..141`) đối chiếu với `10,000` episodes Random (`seed = 42..10041`).
> - **Where**: [nb_10/eval_vs_random.csv](../../experiments/phase3_dp/results/nb_10/eval_vs_random.csv), [nb_14/eval_vs_random.csv](../../experiments/phase3_dp/results/nb_14/eval_vs_random.csv) và các biểu đồ `eval_vs_random.png`, `heatmap_V_pi.png`, `visited_nsa_hist.png` trong `../experiments/phase3_dp/plots/`.
> - **Who**: Huy (nhóm Lab 1) — phục vụ báo cáo Phase 3 và đối chiếu học phần.
> - **How**: `evaluate_dp_policy_real` clip observation vào `CARTPOLE_AUDIT_BOUNDS`, mã hóa bằng `StateDiscretizer` và tra bảng `pi_vi[s_id]` trên `gym.make("CartPole-v1")`.

**Câu chuyện:** Lấy chính sách tối ưu $\pi_{VI}$ giải từ mô hình Phase 2 đem chạy trên `gym.make("CartPole-v1")` thật (`100` episodes, `seed = 42..141`, **clip observation vào `bounds` Phase 2 trước khi digitize**), đối chiếu với Random Agent (`10,000` episodes, `seed = 42`, chuẩn Phase 2 `22.3 ± 11.9`) theo đủ 3 tiêu chí của đề bài.

**Con số:**

| Tiêu chí so sánh (Mục 4.5) | Random Agent (`10,000` ep) | DP Policy `π_VI` — `NB = 10` (`100` ep) | DP Policy `π_VI` — `NB = 14` (`100` ep) |
| :--- | :---: | :---: | :---: |
| **1. Reward trung bình (`mean ± std`)** | `22.26 ± 11.92` | **`329.23 ± 114.11`** (`14.8×` Random) | `325.32 ± 119.64` (`14.6×` Random) |
| `min` / `median` / `max` | `8` / `19.0` / `113` | **`157`** / `295.5` / **`500`** | `138` / `294.5` / **`500`** |
| Tỉ lệ đạt tối đa `500` bước | `0.0%` | `17.0%` (`17/100` ván) | `18.0%` (`18/100` ván) |
| **2. Tốc độ hội tụ** | Không học (không hội tụ) | **VI: `969` sweeps (`0.905s`)** / PI: `8` vòng | VI: `1,376` sweeps (`4.240s`) / PI: `11` vòng |
| **3. Độ ổn định (`CV = std/mean`) & Nguyên nhân dừng** | `CV = 53.6%` (đổ gậy ngẫu nhiên sau ~22 bước) | `CV = 34.7%` · **`0` ván đổ gậy**, `83/83` ván dừng sớm do trôi `|x| ≥ 2.4` | `CV = 36.8%` · **`0` ván đổ gậy**, `82/82` ván dừng sớm do trôi `|x| ≥ 2.4` |
| Mật độ mẫu Phase 2 trên đường đi thật `n(s,a)` | — | `mean = 25.6`, `min = 10`, `unseen = 0.00%` | `mean = 6.2`, `min = 1`, `p10 = 2`, `unseen = 0.00%` |

![Mục 4.5: Boxplot độ dài episode trên CartPole-v1 thật — DP (NB = 10) vs Random](../../experiments/phase3_dp/plots/nb_10/eval_vs_random.png)

![Lát cắt V*(s) và ranh giới hành động π*(s) trên mặt phẳng θ × θ̇ (NB = 10)](../../experiments/phase3_dp/plots/nb_10/heatmap_V_pi.png)

![Chẩn đoán mật độ mẫu Phase 2 n(s,a) tại các state mà π_DP đi qua (NB = 10)](../../experiments/phase3_dp/plots/nb_10/visited_nsa_hist.png)

**Câu trả lời & Phân tích lỗi (Error Analysis):**
1. **Chính sách DP vượt trội Random Agent (~`14.8×`):** Ván tệ nhất của DP (`min = 157` ở `NB = 10`) vẫn cao hơn cả ván may mắn nhất trong `10,000` ván của Random (`max = 113`). Trên `heatmap_V_pi.png` (lát cắt `θ × θ̇` tại `x_bin = 5, v_bin = 5`), ranh giới trắng phân tách `L` / `R` tạo thành dải chéo rõ nét theo quy luật giữ thăng bằng $\theta + c\,\dot{\theta} = 0$, và hai góc chết $(\theta < 0, \dot{\theta} < 0)$ / $(\theta > 0, \dot{\theta} > 0)$ có $V^*$ thấp sẫm màu đúng vật lý.
2. **Vì sao $\pi_{\text{DP}}$ mới đạt `329.2` (`17%` chạm `500`) thay vì `500/500`?** Kiểm tra trực tiếp từng episode cho thấy **`0/100` ván bị đổ gậy** ($|\theta| > 12^\circ$), nhưng **`100%` các ván kết thúc sớm (`83/83` ở `NB = 10`, `82/82` ở `NB = 14`) đều do xe trôi dần vượt biên $|x| \ge 2.4$**! Nguyên nhân nằm ở dữ liệu Phase 2:
   - Phase 2 lấy mẫu **đồng đều trên toàn hộp 4D** (không on-policy), nên `500k` mẫu phải dàn trải đều cho cả các góc chết mà policy thật không bao giờ đi vào; vùng trung tâm cân bằng chỉ nhận trung bình `25.6` mẫu/cặp (`NB = 10`, như trong `visited_nsa_hist.png`) và tụt còn **`6.2` mẫu/cặp** ở `NB = 14`.
   - Thêm vào đó, mỗi bin trục $x$ rộng `0.48 m` (`NB = 10`), làm mờ tốc độ trôi nhỏ của xe nên policy giữ gậy đứng rất vững nhưng phản ứng kéo xe về tâm $x = 0$ còn chậm.

---

## 9. So sánh `NB = 10` vs `NB = 14` (Step 7)

**Câu chuyện:** Tăng độ mịn lưới từ `NB = 10` lên `NB = 14` với cùng ngân sách `500,000` mẫu Phase 2 làm giảm độ rộng mỗi ô (giảm discretization bias), nhưng số state phình to `3.84×` ($10^4 \to 14^4 = 38,416$), kéo theo chi phí tính toán tăng mạnh và mật độ dữ liệu mỗi cặp $(s, a)$ bị pha loãng gần `4×`.

**Con số — Bảng đối chiếu 2 dòng `NB = 10` vs `NB = 14`:**

| `NB` | $S$ / `nnz` | Coverage / Cặp trống | VI (sweeps / time / RSS) | PI-iter (vòng / sw / time / RSS) | PI-spsolve (vòng / time / RSS) | $V_{\max}$ (`% V≥99`) | Eval thật (`mean ± std`, `min`, `%500`) | Visited `n(s,a)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10`** | `10,000` / `134,006` | **`100.00%`** / `0` | `969` / **`0.905s`** / `126.1 MB` | `8` / `4,676` / **`1.015s`** / `129.4 MB` | `8` / **`10.10s`** / `227.3 MB` | `82.91` (`0.00%`) | **`329.2 ± 114.1`**, `157`, `17%` | `25.6` (`min 10`) |
| **`14`** | `38,416` / `297,154` | `99.86%` / `110` (`0.143%`) | `1,376` / `4.240s` (`4.7×`) / `132.9 MB` | `11` / `9,774` / `6.310s` (`6.2×`) / `140.4 MB` | `11` / **`120.20s` (`11.9×`)** / **`516.5 MB`** | **`100.00` (`21.98%`)** | `325.3 ± 119.6`, `138`, `18%` | **`6.2` (`min 1`)** |

![Q1: Tốc độ hội tụ max|ΔV| theo tổng sweep tích lũy (NB = 14)](../../experiments/phase3_dp/plots/nb_14/convergence.png)

![Q2: So sánh thời gian chạy và Peak RSS RAM theo phương pháp (NB = 14)](../../experiments/phase3_dp/plots/nb_14/resources.png)

![Mục 4.5: Boxplot độ dài episode trên CartPole-v1 thật — DP (NB = 14) vs Random](../../experiments/phase3_dp/plots/nb_14/eval_vs_random.png)

![Lát cắt V*(s) và ranh giới hành động π*(s) trên mặt phẳng θ × θ̇ (NB = 14)](../../experiments/phase3_dp/plots/nb_14/heatmap_V_pi.png)

![Chẩn đoán mật độ mẫu Phase 2 n(s,a) tại các state mà π_DP đi qua (NB = 14)](../../experiments/phase3_dp/plots/nb_14/visited_nsa_hist.png)

**Câu trả lời (Trade-off & Nguyên nhân `21.98%` state chạm `V ≈ 100` ở `NB = 14`):**
- **Tại sao `NB = 14` có tới `8,444 / 38,416` state (`21.98%`) đạt $V^* \ge 99$ (đỉnh $V_{\max} \approx 100 = \frac{1}{1 - 0.99}$), nhìn thấy dải vàng bệt trên `nb_14/heatmap_V_pi.png`?** Do **aliasing kết hợp mật độ mẫu thưa** (`λ = 6.51`, `visited mean n(s,a) = 6.2`, `10%` bước thật rơi vào ô chỉ có $\le 2$ mẫu Phase 2): trong tập con các ô ở vùng giữa, không có mẫu nào quan sát được chuyển ra `TERM`, tạo thành **các vòng lặp kín (closed communicating classes)** trong $\hat{P}$. Mô hình ảo tưởng rằng đứng trong vùng đó sẽ sống mãi mãi ($V = 100$), làm **phẳng mất gradient giá trị theo $x$** và gây ra các vết răng cưa/đảo nhiễu trên ranh giới $\pi^*$ (thấy rõ ô `L` cô lập tại $\theta \approx +9.5^\circ$ trên heatmap `NB = 14`).
- **Kết luận trade-off:** Với dữ liệu cố định `500k` mẫu, tăng từ `NB = 10` lên `NB = 14` làm **chi phí tính toán tăng `4.7×`–`11.9×`**, **RAM của `PI-spsolve` tăng `3.8×` (`+389 MB`)**, xuất hiện `110` cặp trống và `21.98%` state bão hòa ảo ở `V = 100`, trong khi hiệu năng thật **không tăng mà còn giảm nhẹ** (`329.2 → 325.3`, `min` giảm `157 → 138`). **`NB = 10` là điểm cân bằng tốt hơn rõ rệt** ở mức `500k` mẫu.

---

## 10. Mục 5 — Trả lời 5 câu hỏi phân tích bản chất (Step 8)

1. **DP có cần model không?**
   **Có — bắt buộc.** Cả Bellman Expectation ($R_\pi + \gamma P_\pi V$) lẫn Bellman Optimality ($\max_a [R_a + \gamma P_a V]$) đều phải tính kỳ vọng tường minh qua toàn bộ ma trận $P(s'|s, a)$ và $R(s, a)$; trong Phase 3 ta nạp trực tiếp `P_0, P_1` (`134k`–`297k` `nnz`) và không gọi môi trường thật lần nào trong lúc giải `VI`/`PI`.
2. **Vì sao phải ước lượng $\hat{P}$ trước khi chạy DP?**
   Vì trong bài toán RL thực tế (`CartPole-v1` là hộp đen vật lý liên tục), agent không có sẵn bảng xác suất chuyển trạng thái $P(s'|s, a)$ dưới dạng ma trận hữu hạn. Phase 2 buộc phải lấy `500k` mẫu và đếm tần suất để dựng $(\hat{P}, \hat{R})$ làm đầu vào cho DP — và chất lượng $\pi_{\text{DP}}$ bị giới hạn trực tiếp bởi sai số của $\hat{P}$ (mật độ giảm từ `25.6` xuống `6.2` mẫu/cặp ở `NB = 14` lập tức gây ảo giác `V = 100` trên `21.98%` state).
3. **Với `100,000` state (`NB = 18`, $S = 104,976$), DP còn khả thi không? (Tính toán vs Dữ liệu)**
   - *Về tính toán:* `PI-spsolve` gần như **bất khả thi** do LU fill-in (chỉ ở `38.4k` state đã tốn `120.2s` và `516.5 MB` Peak RSS), còn `VI` thưa vẫn chạy được trong vài giây (`~3.2s`–`4.8s` với `nnz = 380k`–`1.35M`).
   - *Về dữ liệu (nút cổ chai thật sự):* Với `500k` mẫu ở `NB = 18`, mật độ rơi xuống $\lambda = 2.38$ mẫu/`(s,a)`, `Coverage` chỉ còn `90.75%`, mô phỏng bị dừng do ô trống tới `81.8%` (số đo Phase 2); muốn đạt lại mật độ an toàn $\lambda = 25$ như `NB = 10` cần tới **`~5.25 triệu` mẫu** — dữ liệu tăng theo $NB^4$ mới là rào cản chết người trước cả CPU!
4. **Vì sao DP khó áp dụng cho môi trường liên tục?**
   DP bảng phải duyệt và lưu $V(s), P(s'|s, a)$ cho từng trạng thái rời rạc, nhưng không gian liên tục $\mathbb{R}^d$ có vô hạn điểm. Khi ép rời rạc hóa đều $NB$ bins mỗi chiều, số trạng thái bùng nổ theo hàm mũ $NB^d$ (**Curse of Dimensionality** — mới $d=4$ ở CartPole mà $10^4 \to 14^4 \to 18^4$ đã nhảy từ `10k` lên `105k`), đồng thời luôn chịu trade-off giữa **aliasing** (ô thô như `x` rộng `0.48 m` khiến xe trôi biên) và **thiếu dữ liệu** (ô mịn gây `21.98%` state bão hòa `V = 100`).
5. **Ưu điểm và nhược điểm lớn nhất của Model-Based DP là gì?**
   - *Ưu điểm lớn nhất:* Khi đã có mô hình $(\hat{P}, \hat{R})$ đủ tốt, DP hội tụ **rất nhanh, tất định, có bảo chứng tối ưu toàn cục** (`0.905s` cho `NB = 10`, nâng return lên `329.2`, gấp `14.8×` Random mà không cần thêm bất kỳ tương tác nào với môi trường thật).
   - *Nhược điểm lớn nhất:* Phụ thuộc tuyệt đối vào độ chính xác của mô hình ước lượng (**model bias / aliasing** gây lệch giữa $V_{\text{model}}$ và thực tế) và **không mở rộng được lên không gian chiều cao** (bùng nổ $O(NB^d)$ cho cả dữ liệu lẫn bộ nhớ/tính toán, đặc biệt với giải hệ trực tiếp `spsolve`).

---

## 11. Giới hạn & Bảng tự kiểm Tiêu chí hoàn thành

### Giới hạn thí nghiệm
1. **Lấy mẫu offline đồng đều (không on-policy):** Mô hình Phase 2 sinh từ `1` seed cố định (`seed = 42`) trải đều trên toàn hộp `bounds`, nên vùng quỹ đạo thật mà policy đi qua không được tập trung lấy mẫu dày hơn → gây hiện tượng trôi biên `|x| ≥ 2.4` trên `82–83%` ván thật.
2. **Rời rạc hóa đều theo từng trục:** Chia đều $NB$ bins cho cả 4 chiều làm tốn ngân sách state cho các chiều ít nhạy hơn, đồng thời tạo vòng lặp kín (aliasing) ở `NB = 14` khiến `21.98%` state bão hòa $V \approx 100$.
3. **Ngưỡng dừng `PI-iter`:** Phải siết $\varepsilon_{\text{eval}} = 10^{-7}$ (chặt hơn `10×` so với $\varepsilon_{VI} = 10^{-6}$) để khử hệ số khuếch đại $\frac{\gamma}{1-\gamma} = 99$ và đạt điều kiện chéo `< 1e-5`.

### Bảng tự kiểm Tiêu chí hoàn thành

| Tiêu chí tự kiểm | Kết quả `NB = 10` | Kết quả `NB = 14` | Trạng thái |
| :--- | :---: | :---: | :---: |
| `V.shape == (S + 1,)` và `V[TERM] == 0` | `(10001,)`, `0.0` | `(38417,)`, `0.0` | **PASS** |
| `V.max() <= 100` (nêu rõ nguyên nhân nếu nhiều state sát 100) | `82.91` (`0.00%` $\ge 99$) | `99.9999` (`21.98%` $\ge 99$ — đã giải thích aliasing + vòng lặp kín) | **PASS** |
| Step 0 Toy MDP khớp `(4.17, 2.88)` và $\pi^* = (a_0, a_1)$ | VI / PI-iter / PI-spsolve khớp `(4.1727, 2.8777)` | — | **PASS** |
| `max|V_iter - V_direct| < 1e-5` | `6.64e-6 < 1e-5` | `1.96e-6 < 1e-5` | **PASS** |
| `VI` và `PI` cùng chính sách $\pi$ (hoặc giải thích khác biệt) | `100.00%` (`0` state khác) | `99.969%` (`12` state hòa $Q \le 2.22\times 10^{-16}$) | **PASS** |
| Unit tests: tổng hàng `P = 1`, `TERM` self-loop, Toy MDP | Đầy đủ trong [`test_phase3_dp.py`](../../tests/test_phase3_dp.py) | Đầy đủ trong [`test_phase3_dp.py`](../../tests/test_phase3_dp.py) | **PASS** |
| Không chỉnh sửa Phase 1 & Phase 2 | Đã giữ nguyên vẹn toàn bộ artifact Phase 1/2 | — | **PASS** |

---

## 12. Tái lập (Reproducibility)

Chạy từ thư mục gốc repository (`Reinforcement_Learning_Course`):

- **Lệnh chạy đầy đủ (Step 0 → Step 7, 3 subprocess/phương pháp):**
  ```powershell
  python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins 10 14 --runs 3 --gamma 0.99 --eps 1e-6 --eps-eval 1e-7 --eval-episodes 100 --random-episodes 10000 --seed 42 --worker-timeout 180
  ```
- **Lệnh chạy toàn bộ unit test kiểm chứng Phase 3:**
  ```powershell
  python -m pytest labs/lab1_rl_foundations/tests/test_phase3_dp.py -v
  ```
- **Môi trường & Phiên bản đã xác minh:**
  - `OS`: `Windows-11-10.0.26300-SP0` · `Python`: `3.13.14`
  - `gymnasium`: `1.4.0` · `numpy`: `2.5.1` · `scipy`: `1.18.0` · `matplotlib`: `3.11.0` · `psutil`: `7.2.2`
  - `seed`: `42` · `γ`: `0.99` · `ε`: `1e-6` · `ε_eval`: `1e-7`
