# Lab 1 · Phase 2 · MDP Formulation, State Discretization & Model-Based MDP Estimation

- **Motivation/Background**: Phase 1 cho thấy Random Agent không thể giữ cân bằng `CartPole-v1` (trung bình `23.77` bước) và môi trường có không gian trạng thái liên tục 4 chiều, chưa thể áp dụng trực tiếp Dynamic Programming dạng bảng. Cần mô hình hóa `CartPole-v1` thành MDP hữu hạn thông qua rời rạc hóa trạng thái và ước lượng xác suất chuyển $\hat{P}(s'\mid s,a)$ cùng phần thưởng $\hat{R}(s,a)$ từ dữ liệu mẫu — đồng thời kiểm định chất lượng mô hình hoàn toàn độc lập với DP/VI.
- **Purpose**: Trình bày đầy đủ Mục 4.1–4.3 của đề Lab 1: (1) mô hình hóa MDP, (2) rời rạc hóa trạng thái kèm bảng chỉ số trạng thái `0 .. NB⁴ - 1` + `TERM`, và (3) ước lượng & kiểm định mô hình Model-Based MDP từ `500,000` mẫu trên 6 độ phân giải `NB ∈ {4, 6, 8, 10, 14, 18}` (tuyệt đối KHÔNG chạy DP/VI trong Phase 2).
- **Overview Pipeline**: Sinh `500,000` transitions liên tục (`uniform`, `seed=42`, kiểm tra toàn vẹn SHA-256) → rời rạc hóa bằng [StateDiscretizer](../../legacy/model_audit.py#L49-L130) thành lưới `NB⁴ + 1` → ước lượng ma trận thưa CSR $\hat{P}, \hat{R}$ qua [model_audit.py](../../legacy/model_audit.py) → kiểm định Coverage vs $\lambda$ (Q1) và rollout thuần trong $\hat{P}$ so với môi trường thật (Q2) qua [run_phase2_audit.py](../../legacy/run_phase2_audit.py).
- **Detailed Plan**: §1 Mục 4.1 Mô hình hóa MDP & Mục 4.2 Rời rạc hóa + Bảng chỉ số trạng thái; §2 Cấu hình thực nghiệm & Kiểm tra dữ liệu thô; §3 Mục 4.3 Khái niệm Sample & Công thức ước lượng $(\hat{P}, \hat{R})$; §4 Artifacts & Ví dụ tra cứu CSR thực tế (`NB=10`); §5 Bảng 5W1H tổng hợp 6 mức `NB`; §6 Trả lời Q1 (Coverage vs $\lambda$) & Q2 (Độ chính xác mô hình) + Chọn lưới; §7 Hạn chế & Phạm vi; §8 Lệnh tái lập; Phụ lục A (5W1H Metrics) & Phụ lục B (Thuật ngữ).
- **References**: [Lab1.pdf](../../../../docs/assignments/Lab1.pdf), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE1_REPORT.md](PHASE1_REPORT.md), [model_audit.py](../../legacy/model_audit.py), [audit_plots.py](../../legacy/audit_plots.py), [run_phase2_audit.py](../../legacy/run_phase2_audit.py), [summary.csv](../../experiments/phase2_model_audit/results/summary.csv), [coverage_grid.csv](../../experiments/phase2_model_audit/results/coverage_grid.csv), [RESULTS_REPORTING.md](../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-13T21:43:10+07:00
- **Last Updated**: 2026-12-21T10:50:00+07:00

`[STATUS: COMPLETED]`

---

## Table of Contents

- [1. Mục 4.1 & 4.2 · Mô hình hóa MDP, Rời rạc hóa & Bảng chỉ số trạng thái](#1-mục-41--42--mô-hình-hóa-mdp-rời-rạc-hóa--bảng-chỉ-số-trạng-thái)
- [2. Cấu hình thực nghiệm & Kiểm định dữ liệu thô (`500,000` mẫu)](#2-cấu-hình-thực-nghiệm--kiểm-định-dữ-liệu-thô-500000-mẫu)
- [3. Mục 4.3 · Sample là gì & Ước lượng Model-Based MDP](#3-mục-43--sample-là-gì--ước-lượng-model-based-mdp)
- [4. Hiện vật sinh ra & Ví dụ tra cứu thực tế trên lưới `NB = 10`](#4-hiện-vật-sinh-ra--ví-dụ-tra-cứu-thực-tế-trên-lưới-nb--10)
- [5. Bảng kết quả 5W1H tổng hợp (6 mức `NB` tại `N = 500,000`)](#5-bảng-kết-quả-5w1h-tổng-hợp-6-mức-nb-tại-n--500000)
- [6. Trả lời các câu hỏi phân tích (Q1, Q2 & Trade-off số bins)](#6-trả-lời-các-câu-hỏi-phân-tích-q1-q2--trade-off-số-bins)
- [7. Hạn chế, Phạm vi Phase 2 & Tách biệt với Phase 3](#7-hạn-chế-phạm-vi-phase-2--tách-biệt-với-phase-3)
- [8. Lệnh tái lập & Kiểm thử tự động](#8-lệnh-tái-lập--kiểm-thử-tự-động)
- [Phụ lục A · Mô tả 5W1H cho từng chỉ số](#phụ-lục-a--mô-tả-5w1h-cho-từng-chỉ-số)
- [Phụ lục B · Bảng thuật ngữ ngắn](#phụ-lục-b--bảng-thuật-ngữ-ngắn)

---

## 1. Mục 4.1 & 4.2 · Mô hình hóa MDP, Rời rạc hóa & Bảng chỉ số trạng thái

### 1.1. Mục 4.1 — Mô hình hóa `CartPole-v1` dưới dạng MDP

Một Markov Decision Process (MDP) được định nghĩa bởi bộ 5 thành phần $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

| Thành phần | Định nghĩa trên `CartPole-v1` |
| :--- | :--- |
| Tập trạng thái $\mathcal{S}$ | Vector liên tục 4 chiều $s = (x, \dot{x}, \theta, \dot{\theta}) \in \mathbb{R}^4$ (vị trí xe, vận tốc xe, góc cột, vận tốc góc) |
| Tập hành động $\mathcal{A}$ | Hữu hạn rời rạc $\mathcal{A} = \{0, 1\}$ (`0`: lực `-10 N` sang trái, `1`: lực `+10 N` sang phải) |
| Hàm chuyển $P(s'\mid s, a)$ | Động lực học Euler bước $\tau = 0.02\text{ s}$ của Gymnasium `CartPoleEnv`; với trạng thái liên tục là tất định, nhưng sau khi rời rạc hóa thành ô bin trở thành phân phối xác suất rời rạc |
| Phần thưởng $R(s, a)$ | $+1.0$ cho mọi bước chuyển (kể cả bước dẫn tới trạng thái thất bại `TERM`) |
| Điều kiện kết thúc | `terminated` khi $\|x\| > 2.4\text{ m}$ hoặc $\|\theta\| > 12^\circ$ (`0.20944 rad`), ánh xạ về trạng thái hấp thụ `TERM`; `truncated` khi đạt `500` bước |
| Hệ số chiết khấu $\gamma$ | Giá trị chuẩn cho bài toán kiểm soát lâu dài (ví dụ $\gamma = 0.99$ khi sang bước lập kế hoạch DP ở Phase 3) |

- **Tại sao `CartPole-v1` không phải Finite MDP?** Mỗi biến trạng thái là số thực liên tục (ngay riêng $x \in [-2.4, 2.4]$ đã chứa vô hạn giá trị), nên $|\mathcal{S}| = \infty$.
- **Tại sao không thể áp dụng trực tiếp Dynamic Programming dạng bảng?** DP dạng bảng (Value Iteration / Policy Iteration) đòi hỏi (i) liệt kê hữu hạn toàn bộ bảng giá trị $V(s)$ cho mọi $s \in \mathcal{S}$, và (ii) biết tường minh phân phối xác suất chuyển $P(s'\mid s,a)$ cùng $R(s,a)$. Với `CartPole-v1` gốc, cả hai điều kiện đều chưa thỏa — cần rời rạc hóa (Mục 4.2) và ước lượng mô hình từ dữ liệu mẫu (Mục 4.3).

### 1.2. Mục 4.2 — Rời rạc hóa trạng thái & Xây dựng bảng chỉ số trạng thái

Để biến không gian trạng thái liên tục thành không gian trạng thái rời rạc hữu hạn mà **không dùng bất kỳ thuật toán DP hay rollout nào**, [StateDiscretizer](../../legacy/model_audit.py#L49-L130) thực hiện 3 bước thuần hình học:

1. **Chia mỗi chiều trạng thái thành $N_B$ khoảng đều (bins)** trên vùng hoạt động hợp lệ trước khi ngã của `CartPole-v1` (`CARTPOLE_AUDIT_BOUNDS`):
   - Vị trí xe $x \in [-2.4, +2.4]\text{ m}$ (đúng ngưỡng dừng `terminated` của `CartPole-v1`; khi $N_B = 10$, độ rộng mỗi bin $\Delta x = 0.48\text{ m}$).
   - Vận tốc xe $\dot{x} \in [-3.0, +3.0]\text{ m/s}$ (chặn biên vì giới hạn gốc là $\pm\infty$; khi $N_B = 10$, $\Delta \dot{x} = 0.60\text{ m/s}$).
   - Góc cột $\theta \in [-12^\circ, +12^\circ] = [-0.20944, +0.20944]\text{ rad}$ (đúng ngưỡng dừng `terminated`; khi $N_B = 10$, $\Delta \theta = 2.4^\circ = 0.04189\text{ rad}$).
   - Vận tốc góc $\dot{\theta} \in [-3.0, +3.0]\text{ rad/s}$ (chặn biên vì giới hạn gốc là $\pm\infty$; khi $N_B = 10$, $\Delta \dot{\theta} = 0.60\text{ rad/s}$).
   - Mỗi chiều dùng $N_B - 1$ mốc nội bộ (`np.linspace(lo, hi, NB + 1)[1:-1]`) và `np.digitize(..., right=False)`, nên mọi giá trị vượt biên trái/phải tự động gán vào bin `0` hoặc `NB - 1`.
2. **Tạo không gian trạng thái rời rạc hữu hạn:**
   - Số trạng thái không kết thúc (non-terminal): $|\mathcal{S}_{\text{grid}}| = N_B^4$ (ví dụ $N_B = 10 \Rightarrow 10^4 = 10{,}000$ trạng thái, tổng $2 \times 10^4 = 20{,}000$ cặp $(s, a)$).
   - Bổ sung đúng **1 trạng thái hấp thụ** `TERM` có chỉ số `terminal_state = NB^4` (`10,000` khi $N_B = 10$) để đại diện cho mọi bước `terminated=True`, giúp tránh nhầm lẫn trạng thái thất bại với ô biên còn sống. Tổng số chỉ số trạng thái là $|\mathcal{S}| = N_B^4 + 1$.
3. **Xây dựng bảng chỉ số trạng thái (Mixed-Radix Indexing):**
   Mỗi bộ 4 chỉ số bin $(i_x, i_{\dot{x}}, i_\theta, i_{\dot{\theta}}) \in \{0, \dots, N_B - 1\}^4$ được ánh xạ song ánh 1–1 sang một số nguyên `state_id`:
   $$\text{state\_id} = i_x \cdot N_B^3 + i_{\dot{x}} \cdot N_B^2 + i_\theta \cdot N_B + i_{\dot{\theta}} \in \{0, 1, \dots, N_B^4 - 1\}$$
   Và ánh xạ ngược `decode(state_id)` khôi phục chính xác bộ 4 chỉ số bin (`np.unravel_index`), trả về `(-1, -1, -1, -1)` cho `TERM = NB^4`.

#### Bảng chỉ số trạng thái mẫu cho lưới chuẩn $N_B = 10$ (`state_id = 0 .. 9999` + `TERM = 10000`)

*(Bảng dưới đây hoàn toàn thuần rời rạc hóa theo Mục 4.2 — được xác định trước khi thu thập bất kỳ mẫu nào và độc lập với DP/VI.)*

| `state_id` | Bộ 4 chỉ số $(i_x, i_{\dot{x}}, i_\theta, i_{\dot{\theta}})$ | Khoảng $x$ (m) | Khoảng $\dot{x}$ (m/s) | Khoảng $\theta$ (rad / độ) | Khoảng $\dot{\theta}$ (rad/s) | Ý nghĩa vật lý |
| ---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `0` | `(0, 0, 0, 0)` | `[-2.40, -1.92)` | `[-3.00, -2.40)` | `[-0.2094, -0.1676)` (`-12.0°..-9.6°`) | `[-3.00, -2.40)` | Góc biên trái thấp nhất |
| `4444` | `(4, 4, 4, 4)` | `[-0.48, 0.00)` | `[-0.60, 0.00)` | `[-0.0419, 0.0000)` (`-2.4°..0.0°`) | `[-0.60, 0.00)` | Sát tâm cân bằng (phía âm) |
| `5555` | `(5, 5, 5, 5)` | `[0.00, +0.48)` | `[0.00, +0.60)` | `[0.0000, +0.0419)` (`0.0°..+2.4°`) | `[0.00, +0.60)` | Sát tâm cân bằng (chứa gốc `(0,0,0,0)`) |
| `5595` | `(5, 5, 9, 5)` | `[0.00, +0.48)` | `[0.00, +0.60)` | `[+0.1676, +0.2094]` (`+9.6°..+12.0°`) | `[0.00, +0.60)` | Sát ngưỡng ngã góc phải (`+12°`) |
| `9999` | `(9, 9, 9, 9)` | `[+1.92, +2.40]` | `[+2.40, +3.00]` | `[+0.1676, +0.2094]` (`+9.6°..+12.0°`) | `[+2.40, +3.00]` | Góc biên phải cao nhất |
| `10000` | `(-1, -1, -1, -1)` | *Absorbing* | *Absorbing* | *Absorbing* (`\|x\| > 2.4` hoặc `\|θ\| > 12°`) | *Absorbing* | Trạng thái kết thúc `TERM` |

#### Bảng kích thước không gian trạng thái theo 6 độ phân giải $N_B$

| $N_B$ (bins/chiều) | Số trạng thái lưới $N_B^4$ | Tổng trạng thái ($N_B^4 + 1$) | Số cặp $(s, a)$ ($2 \cdot N_B^4$) | Độ rộng $\Delta x$ (m) | Độ rộng $\Delta \theta$ (độ) | $\lambda$ tại $N = 500{,}000$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4` | `256` | `257` | `512` | `1.200` | `6.00°` | `976.56` |
| `6` | `1,296` | `1,297` | `2,592` | `0.800` | `4.00°` | `192.90` |
| `8` | `4,096` | `4,097` | `8,192` | `0.600` | `3.00°` | `61.04` |
| `10` | `10,000` | `10,001` | `20,000` | `0.480` | `2.40°` | `25.00` |
| `14` | `38,416` | `38,417` | `76,832` | `0.343` | `1.71°` | `6.51` |
| `18` | `104,976` | `104,977` | `209,952` | `0.267` | `1.33°` | `2.38` |

---

## 2. Cấu hình thực nghiệm & Kiểm định dữ liệu thô (`500,000` mẫu)

Toàn bộ 6 độ phân giải `NB ∈ {4, 6, 8, 10, 14, 18}` và 5 mốc ngân sách mẫu `N ∈ {10k, 50k, 100k, 250k, 500k}` đều được đánh giá trên **cùng một tập dữ liệu liên tục thô** `cartpole_500k.npz` (`seed = 42`, lấy mẫu đều `uniform` trong `CARTPOLE_AUDIT_BOUNDS` và đẩy qua phương trình Euler chính xác của Gymnasium `CartPoleEnv` trong [step_cartpole_batch](../../legacy/model_audit.py#L132-L168), đã được unit test đối chiếu khớp `1e-6` với `gym.make("CartPole-v1")`).

| Tham số / Kiểm định | Giá trị thực đo (`cartpole_500k.meta.json`) | Nguồn xác minh |
| :--- | :--- | :--- |
| Môi trường & chiến lược lấy mẫu | `CartPole-v1`, `sampling = uniform`, `seed = 42` | [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) |
| Tổng số transitions `N` | `500,000` (5 mốc prefix: `10k, 50k, 100k, 250k, 500k`) | [coverage_grid.csv](../../experiments/phase2_model_audit/results/coverage_grid.csv) |
| Kiểm định reward `r == 1.0` | **100.00%** (`r_min = r_mean = r_max = 1.0`) | `validate_raw_dataset` trong [model_audit.py](../../legacy/model_audit.py#L362-L409) |
| Kiểm định `NaN` / `Inf` | **0** giá trị bất thường | [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) |
| Tỉ lệ `out_of_bounds` (4 chiều) | `0.0%` trên cả `x, x_dot, theta, theta_dot` | [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) |
| Tỉ lệ `action == 0` | `49.95%` (cân bằng đều giữa `0` và `1`) | [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) |
| Tỉ lệ chuyển sang `terminated` | `38,599 / 500,000` (**`7.72%`**) | [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) |
| Dung lượng nén & SHA-256 | `15,128,323` bytes (`~14.4 MB`, gitignored); SHA-256: `ba5e0a7e938df3cfd22f578a713f1637d0847ba76521d5b0e89ebc09b8790fa9` | [cartpole_500k.sha256](../../experiments/phase2_model_audit/results/cartpole_500k.sha256) |
| Baseline thật cho Q2 | `10,000` episodes Random trên `CartPole-v1` (`seed=42..10041`): **`22.26 ± 11.92`** (`SE = 0.12`, `median = 19.0`, `min = 8`, `max = 113`) | [nb_10/metrics.json](../../experiments/phase2_model_audit/results/nb_10/metrics.json) |

---

## 3. Mục 4.3 · Sample là gì & Ước lượng Model-Based MDP

### 3.1. Sample là gì?

Trong học tăng cường dạng Model-Based từ dữ liệu tương tác, **1 sample** là **1 transition (bước chuyển trạng thái)** thu được từ một lần tác động vào động lực học môi trường:
$$\tau_i = (s_i, a_i, r_i, s'_i, \text{terminated}_i)$$
trong đó $s_i \in \mathbb{R}^4$ là trạng thái trước bước đi, $a_i \in \{0, 1\}$ là hành động chọn tại $s_i$, $r_i = +1$ là phần thưởng tức thì, $s'_i \in \mathbb{R}^4$ là trạng thái sau một bước vật lý $\Delta t = 0.02\text{ s}$, và $\text{terminated}_i \in \{\text{False}, \text{True}\}$ báo hiệu bước này đã vượt ngưỡng thất bại chưa.

Khi ánh xạ sang không gian rời rạc $N_B$:
- Trạng thái đầu được mã hóa thành $u_i = \text{encode}(s_i) \in \{0, \dots, N_B^4 - 1\}$.
- Trạng thái đích được mã hóa thành $v_i = \text{TERM}$ (`NB^4`) nếu $\text{terminated}_i = \text{True}$, ngược lại $v_i = \text{encode}(s'_i)$.

> **Vì sao Phase 2 dùng lấy mẫu đều (`uniform`) thay vì chỉ rollout Random?** Trong rollout Random xuất phát gần tâm `[-0.05, 0.05]`, hầu hết 20,000 cặp $(s, a)$ ở vùng biên không bao giờ được thăm (< 2% lưới được phủ). Lấy mẫu đều trên toàn vùng hợp lệ cho phép đo chính xác quan hệ lý thuyết giữa số mẫu $N$, số bins $N_B$, độ phủ Poisson $1 - e^{-\lambda}$ và sai số ước lượng trên toàn không gian trạng thái.

### 3.2. Công thức ước lượng $\hat{P}(s'\mid s,a)$ và $\hat{R}(s,a)$

Với mỗi cặp $(s, a)$ có tổng số lần xuất hiện $N(s, a) = \sum_{s'} \text{count}(s, a, s') > 0$:

$$\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)}, \qquad \hat{R}(s, a) = \frac{1}{N(s, a)} \sum_{i : (u_i, a_i) = (s, a)} r_i$$

- Với mọi cặp $(s, a)$ đã thăm, tổng xác suất hàng $\sum_{s'=0}^{N_B^4} \hat{P}(s'\mid s, a) = 1.0$ (đã kiểm chứng với sai số `1e-12` trong [test_phase2_audit.py](../../tests/test_phase2_audit.py)).
- Trạng thái hấp thụ `TERM` có $\hat{R}(\text{TERM}, a) = 0$.
- Ma trận đếm `counts_a0`, `counts_a1` và ma trận chuyển $\hat{P}_0, \hat{P}_1$ được lưu dạng **CSR sparse matrix** (`scipy.sparse.csr_matrix`), giúp tiết kiệm bộ nhớ cực lớn (ở `NB = 18`, ma trận đầy sẽ có $(104{,}977)^2 \approx 1.1 \times 10^{10}$ ô/hành động, trong khi dạng thưa CSR chỉ có tổng `nnz = 379,826` phần tử khác 0 cho cả 2 hành động!).

---

## 4. Hiện vật sinh ra & Ví dụ tra cứu thực tế trên lưới `NB = 10`

### 4.1. Danh mục hiện vật tại `experiments/phase2_model_audit/`

| Hiện vật | Theo dõi Git? | Vai trò |
| :--- | :---: | :--- |
| [summary.csv](../../experiments/phase2_model_audit/results/summary.csv) | Có | Bảng tổng hợp 6 mức `NB` tại `N = 500,000` (Coverage, SE, Q2 rollout, KS, Wasserstein-1) |
| [coverage_grid.csv](../../experiments/phase2_model_audit/results/coverage_grid.csv) | Có | Lưới đầy đủ 30 điểm `(NB × N)` cho Q1 |
| [cartpole_500k.meta.json](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json) & [cartpole_500k.sha256](../../experiments/phase2_model_audit/results/cartpole_500k.sha256) | Có | Metadata, sanity check và checksum SHA-256 của tập dữ liệu thô |
| `nb_{4,6,8,10,14,18}/metrics.json` (ví dụ [nb_10/metrics.json](../../experiments/phase2_model_audit/results/nb_10/metrics.json)) | Có | Metric chi tiết từng lưới `NB` |
| [q1_coverage_vs_lambda.png](../../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png) & [q2_model_vs_real_dist.png](../../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png) | Có | Hai biểu đồ phân tích Q1 và Q2 |
| `cartpole_500k.npz`, `nb_*/{counts_a0,counts_a1,n_sa}.npz` | Gitignored (`.gitignore`) | Dữ liệu nhị phân tái sinh cục bộ trong ~22 giây bằng CLI |

### 4.2. Ví dụ tra cứu trực tiếp từ ma trận CSR thực tế (`NB = 10`, `N = 500,000`)

Bảng dưới đây trích trực tiếp từ `nb_10/counts_a0.npz` và `nb_10/counts_a1.npz` vừa sinh cục bộ cho 2 trạng thái điển hình — **tâm cân bằng `5555`** và **sát ngưỡng ngã phải `5595`**:

| Trạng thái `s` `(i_x, i_ẋ, i_θ, i_θ̇)` | Hành động `a` | $N(s, a)$ | $\hat{R}(s, a)$ | Phân phối chuyển thực đo $s' : \text{count}\ (\hat{P})$ | Nhận xét vật lý |
| :--- | :---: | ---: | ---: | :--- | :--- |
| `5555` `(5, 5, 5, 5)` *(tâm cân bằng)* | `0` (trái) | `25` | `1.0` | `5555`: 11 (44.0%), `5556`: 8 (32.0%), `5455`: 2 (8.0%), `5456`: 2 (8.0%), `5466`: 1 (4.0%), `5566`: 1 (4.0%) | Đẩy trái làm $\dot{x}$ giảm (`5→4`) và $\dot{\theta}$ tăng (`5→6`); `0%` rơi vào `TERM` |
| `5555` `(5, 5, 5, 5)` *(tâm cân bằng)* | `1` (phải) | `22` | `1.0` | `5554`: 7 (31.8%), `5555`: 7 (31.8%), `5655`: 5 (22.7%), `5565`: 1 (4.5%), `5654`: 1 (4.5%), `5665`: 1 (4.5%) | Đẩy phải làm $\dot{x}$ tăng (`5→6`) và $\dot{\theta}$ giảm (`5→4`); đối xứng vật lý rõ rệt |
| `5595` `(5, 5, 9, 5)` *(sát góc `+12°`)* | `0` (trái) | `24` | `1.0` | `5596`: 8 (33.3%), `5595`: 5 (20.8%), **`10000 (TERM)`**: **5 (20.8%)**, `5495`: 3 (12.5%), `5496`: 3 (12.5%) | Cột đang sát `+12°`, tiếp tục đẩy trái làm cột ngã thêm (`20.8%` vào `TERM`, `33.3%` tăng $\dot{\theta}$) |
| `5595` `(5, 5, 9, 5)` *(sát góc `+12°`)* | `1` (phải) | `21` | `1.0` | `5594`: 5 (23.8%), `5595`: 5 (23.8%), `5695`: 5 (23.8%), **`10000 (TERM)`**: **5 (23.8%)**, `5694`: 1 (4.8%) | Đẩy phải kéo giảm vận tốc góc (`5→4`), nhưng phần trạng thái nằm sát biên `+12°` với $\dot{\theta}>0$ vẫn vượt ngưỡng (`23.8%` vào `TERM`) |

Đoạn mã tái kiểm tra trực tiếp sau khi chạy CLI Phase 2:

```python
from scipy import sparse

C0 = sparse.load_npz(
    "labs/lab1_rl_foundations/experiments/phase2_model_audit/results/nb_10/counts_a0.npz"
)
row = C0.getrow(5595)
total = int(row.sum())
print({int(s2): (int(c), round(c / total, 4)) for s2, c in zip(row.indices, row.data)})
```

---

## 5. Bảng kết quả 5W1H tổng hợp (6 mức `NB` tại `N = 500,000`)

> **5W1H — Phase 2 Model-Based MDP Audit (`N = 500,000` uniform samples, `6` độ phân giải `NB`, `NO DP/VI`)**
> - **What**: Độ phủ cặp $(s, a)$ (`Coverage %`, lý thuyết Poisson $1 - e^{-\lambda}$), số mẫu tối thiểu `n_min`, sai số chuẩn xác suất chuyển (`SE_mean`, `SE_worst`), $\hat{R}$, và phân phối độ dài `10,000` episodes Random chạy thuần trong $\hat{P}$ so với `10,000` episodes thật (Mean ± Std, Wasserstein-1, KS, `unseen_stop %`).
> - **Why**: Trả lời định lượng hai câu hỏi trọng tâm của Mục 4.2 & 4.3: (1) tăng số bins ảnh hưởng ra sao và cần bao nhiêu mẫu để ước lượng tốt (Q1), (2) mô hình $\hat{P}$ ước lượng có chính xác so với động lực học thật không (Q2).
> - **When**: Đo ngày `2026-12-15T23:13:27+07:00`, `seed = 42` trên tập `cartpole_500k.npz` (SHA-256 `ba5e0a7e...`).
> - **Where**: [summary.csv](../../experiments/phase2_model_audit/results/summary.csv), [coverage_grid.csv](../../experiments/phase2_model_audit/results/coverage_grid.csv), [results/README.md](../../experiments/phase2_model_audit/results/README.md), [q1_coverage_vs_lambda.png](../../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png), [q2_model_vs_real_dist.png](../../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png); chạy trên CPU Windows.
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 2 và đánh giá học phần.
> - **How**: `build_empirical_model_audit` ước lượng CSR $\hat{P}, \hat{R}$ trên cùng 500k mẫu; `simulate_random_episodes_in_model` chạy 10k episodes thuần trong $\hat{P}$ (khởi tạo `U[-0.05, 0.05]^4`, dừng khi gặp `TERM`, `unseen` hoặc `500` bước) và so với `10,000` episodes thật (`22.26 ± 11.92`, `SE = 0.12`, `median = 19.0`).

| `NB` | Trạng thái $N_B^4$ | $\lambda = \frac{N}{2 N_B^4}$ | `nnz` (CSR) | Coverage (%) | Lý thuyết $1 - e^{-\lambda}$ (%) | `Cov ≥ 10` (%) | `n_min` (`SE_worst`) | `SE_mean` | Model Random (10k ep) | Diff vs Real (`22.26`) | Wasserstein-1 / KS | `unseen_stop` (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: |
| `4` | `256` | `976.56` | `4,261` | `100.00` | `100.00` | `100.00` | `879` (`0.017`) | `0.016` | `13.53 ± 9.40` | `-8.73` | `8.73` / `0.429` | `0.00` |
| `6` | `1,296` | `192.90` | `22,510` | `100.00` | `100.00` | `100.00` | `146` (`0.041`) | `0.036` | `15.40 ± 9.80` | `-6.85` | `6.85` / `0.335` | `0.00` |
| `8` | `4,096` | `61.04` | `64,849` | `100.00` | `100.00` | `100.00` | `33` (`0.087`) | `0.064` | `16.81 ± 10.21` | `-5.44` | `5.44` / `0.273` | `0.00` |
| **`10`** | **`10,000`** | **`25.00`** | **`134,004`** | **`100.00`** | **`100.00`** | **`99.98`** | **`9` (`0.167`)** | **`0.100`** | **`17.48 ± 10.26`** | **`-4.77`** | **`4.77` / `0.235`** | **`0.00`** |
| `14` | `38,416` | `6.51` | `297,042` | `99.86` | `99.85` | `12.40` | `0` (`N/A`) | `0.196` | `19.14 ± 10.89` | `-3.12` | `3.12` / `0.158` | `1.18` |
| `18` | `104,976` | `2.38` | `379,826` | `90.75` | `90.76` | `0.02` | `0` (`N/A`) | `0.324` | `9.02 ± 6.77` | `-13.24` | `13.24` / `0.610` | **`81.80`** |

*(Ghi chú: $\hat{R}(s, a) = 1.000$ trên mọi cặp $(s, a)$ đã thăm ở cả 6 mức `NB`; `max_step_stops = 0` trên toàn bộ `6 × 10,000` episodes.)*

---

## 6. Trả lời các câu hỏi phân tích (Q1, Q2 & Trade-off số bins)

### 6.1. Mục 4.2 — Nếu tăng số bins thì điều gì xảy ra? Trade-off giữa độ chính xác và chi phí?

- **Bùng nổ tổ hợp bậc 4 (*Curse of Dimensionality*):** Với 4 chiều trạng thái, số trạng thái tăng theo $N_B^4$: tăng $N_B$ từ `4` lên `18` (gấp `4.5×`) làm số cặp $(s, a)$ tăng từ `512` lên `209,952` (gấp **`410×`**) và số phần tử khác 0 (`nnz`) tăng gần `89×` (`4,261 → 379,826`).
- **Trade-off hai chiều rõ nét (xem Bảng §5):**
  1. **Chiếu từ thô đến mịn (`NB = 4 → 14`):** Mỗi ô bin nhỏ dần ($\Delta\theta: 6.0^\circ \to 1.71^\circ$), giảm mạnh **sai số rời rạc hóa** (*discretization bias*). Khoảng cách Wasserstein-1 giữa mô hình $\hat{P}$ và môi trường thật giảm đều từ **`8.73`** (`NB=4`) xuống **`4.77`** (`NB=10`) và đạt thấp nhất **`3.12`** tại `NB=14` (`model_mean = 19.14` tiệm cận nhất với `22.26`).
  2. **Vượt ngưỡng ngân sách mẫu (`NB = 14 → 18` ở `N = 500k`):** Số mẫu trung bình mỗi cặp $\lambda = N / (2 N_B^4)$ tụt từ `6.51` xuống `2.38`, khiến gần `10%` cặp $(s, a)$ hoàn toàn trống (`n_min = 0`), kéo theo **`81.80%`** episode trong mô hình bị gãy sớm do rơi vào trạng thái chưa từng gặp (`unseen_stop`) — `model_mean` sụp từ `19.14` xuống `9.02` (Wasserstein-1 tăng vọt trở lại **`13.24`**). Đây chính là sự thống trị của **sai số lấy mẫu / thưa dữ liệu** (*sampling & sparsity error*).

### 6.2. Mục 4.3 (Q1) — Cần bao nhiêu samples để ước lượng tốt?

![Q1 Coverage vs Lambda](../../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png)

Biểu đồ [q1_coverage_vs_lambda.png](../../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png) chiếu toàn bộ **30 điểm thực nghiệm** (`6` mức `NB` × `5` mức `N` trong [coverage_grid.csv](../../experiments/phase2_model_audit/results/coverage_grid.csv)) theo tham số vô thứ nguyên $\lambda = \frac{N}{2 N_B^4}$ (số mẫu kỳ vọng trên mỗi cặp $(s, a)$). Cả 30 điểm **hội tụ tuyệt đối lên đúng đường cong lý thuyết Poisson** $1 - e^{-\lambda}$:

| Mốc mật độ mẫu $\lambda$ | Độ phủ lý thuyết $1 - e^{-\lambda}$ | Sai số chuẩn trung bình `SE_mean` $= \frac{0.5}{\sqrt{\lambda}}$ | Ngân sách $N$ cần thiết cho $N_B = 10$ ($20{,}000$ cặp) | Ý nghĩa thực tế |
| :---: | ---: | ---: | ---: | :--- |
| $\lambda = 2.5$ | `91.79%` (`91.63%` thực đo) | `0.316` | `50,000` | Quá thưa — `8.4%` cặp bị rỗng, rollover sụp do `unseen` |
| $\lambda = 5.0$ | `99.33%` (`99.31%` thực đo) | `0.224` | `100,000` | Gần phủ hết nhưng vẫn còn lỗ hổng (`n_min = 0`), chỉ `3.12%` cặp có `≥ 10` mẫu |
| $\lambda = 12.5$ | `100.00%` (`100.00%` thực đo) | `0.141` | `250,000` | Phủ `100%` nhưng `n_min = 2` (`SE_worst = 0.354`) — ước lượng đuôi còn nhiễu |
| **$\lambda = 25.0$** | **`100.00%` (`100.00%` thực đo)** | **`0.100`** | **`500,000`** | **Ngưỡng khuyến nghị tối thiểu:** `99.98%` cặp có `≥ 10` mẫu, `n_min = 9` (`SE_worst = 0.167`), `0%` unseen |
| $\lambda \ge 60$ | `100.00%` | `≤ 0.065` | `≥ 1,200,000` | Độ tin cậy cao (`NB = 8` ở `500k` đạt `n_min = 33`, `SE_worst = 0.087`) |

**Kết luận Q1:** Số mẫu cần thiết **không phải một hằng số cố định** mà tỷ lệ tuyến tính với kích thước lưới theo quy tắc $\mathbf{N \ge 2 \lambda^* \cdot N_B^4}$:
- Để **đạt phủ kín không lỗ hổng** và `SE_mean ≤ 0.10` cần tối thiểu $\lambda^* \approx 25$ (tương ứng $N = 500{,}000$ cho $N_B = 10$, khoảng `1.92 triệu` cho $N_B = 14$, và `5.25 triệu` cho $N_B = 18$).

### 6.3. Mục 4.3 (Q2) — Model ước lượng có chính xác không?

![Q2 Model vs Real Episode Length Distribution](../../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png)

Để kiểm định độ chính xác của mô hình $\hat{P}$ một cách trung thực (không dùng DP/VI), ta mô phỏng `10,000` episodes Random Policy **chạy thuần bên trong ma trận $\hat{P}$** và so sánh phân phối độ dài episode với `10,000` episodes trên môi trường `CartPole-v1` thật (`22.26 ± 11.92`, `median = 19.0`):

1. **Về phần thưởng $\hat{R}(s, a)$:** **Chính xác tuyệt đối (`1.000` tại 100% cặp đã thăm)** vì phần thưởng của `CartPole-v1` là hằng số $+1$.
2. **Về động lực học chuyển $\hat{P}(s'\mid s, a)$:** **Mô hình nắm bắt đúng xu hướng vật lý (xem §4.2) nhưng vẫn có sai lệch hệ thống (under-estimation) so với môi trường thật ở mọi mức `NB`:**
   - Từ `NB = 4` đến `NB = 14`, mọi phân phối mô hình đều dịch sang trái so với phân phối thật (`13.53 → 19.14` bước so với `22.26` bước; `KS` giảm từ `0.429 → 0.158`, `p-value < 10^{-100}`).
   - **Nguyên nhân cốt lõi của độ lệch âm (`-3.12` đến `-8.73` bước):**
     1. *Mất thông tin vị trí trong ô bin (Markov aggregation bias):* Khi rời rạc hóa, trạng thái thật khởi tạo rất gần gốc `[-0.05, +0.05]` bị gộp chung vào các ô trung tâm như `5555` (`x ∈ [0, 0.48)`, `θ ∈ [0°, 2.4°)`, `θ̇ ∈ [0, 0.6)`), nơi các mẫu uniform mang vận tốc và góc trung bình lớn hơn thực tế lúc khởi đầu → mô hình "khuếch tán" nhanh hơn ra phía biên `TERM`.
     2. *Chặn biên vận tốc `±3.0`:* Khi xe hoặc cột tăng tốc vượt `±3.0`, giá trị bị gom vào ô biên cuối cùng.
   - Ở `NB = 18` với `500k` mẫu, mô hình **mất hoàn toàn độ tin cậy** (`model_mean = 9.02`, `unseen_stop = 81.80%`) do mật độ mẫu $\lambda = 2.38$ quá thấp.

### 6.4. Lựa chọn lưới cho giai đoạn tiếp theo

- **Khuyến nghị mặc định an toàn — `NB = 10` (`10,000` trạng thái):** Đạt `100.00%` coverage, `99.98%` cặp có `≥ 10` mẫu, `n_min = 9` (`SE_worst = 0.167`), `0.00%` `unseen_stop`, khớp đúng ví dụ chuẩn `10⁴ = 10,000` của đề bài.
- **Ứng viên độ phân giải cao — `NB = 14` (`38,416` trạng thái):** Gần phân phối thật nhất ở ngân sách `500k` (`19.14` vs `22.26`, `W1 = 3.12`), nhưng cần lưu ý `1.18%` `unseen_stop` (hoặc nâng ngân sách mẫu lên `~2M` nếu muốn đạt `λ ≥ 25`).
- **Bác bỏ `NB = 18` tại `N = 500k`:** Sụp đổ do thưa mẫu (`81.80%` `unseen_stop`).

---

## 7. Hạn chế, Phạm vi Phase 2 & Tách biệt với Phase 3

1. **Giới hạn phạm vi Phase 2:** Module [model_audit.py](../../legacy/model_audit.py) và [run_phase2_audit.py](../../legacy/run_phase2_audit.py) chỉ thực hiện Mục 4.1–4.3 (**tuyệt đối không chạy Value Iteration hay Policy Iteration**) nhằm đánh giá độ trung thực của mô hình $\hat{P}, \hat{R}$ độc lập với thuật toán lập kế hoạch.
2. **Phạm vi lấy mẫu `uniform` vs `rollout`:** Báo cáo sử dụng `uniform` trên `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]` để khảo sát độ phủ toàn lưới. CLI cũng hỗ trợ `--sampling rollout` để so sánh trực tiếp độ thưa của lấy mẫu theo quỹ đạo.
3. **Tách biệt minh bạch với pipeline Phase 3:** Nghiên cứu Dynamic Programming 3 seeds ở Phase 3 ([ANALYSIS_ANSWERS.md](../reports/ANALYSIS_ANSWERS.md), [run_study.py](../../legacy/run_study.py)) sử dụng pipeline thu mẫu rollout trên biên `observation_space` mặc định Gymnasium (`±4.8 / ±0.41888 / ±4.0`) với 3 seeds `[42, 10042, 20042]`. Sự tách biệt này được ghi nhận đầy đủ trong [FINAL_REPORT.md](../reports/FINAL_REPORT.md) và [AUDIT_LAB1_PHASE1_PHASE2.md](../../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md).

---

## 8. Lệnh tái lập & Kiểm thử tự động

```powershell
# Chạy lại toàn bộ thực nghiệm Phase 2 (sinh lại raw 500k, CSR counts, CSV, JSON và 2 biểu đồ PNG)
python -m labs.lab1_rl_foundations.legacy.run_phase2_audit --sampling uniform --seed 42

# Chạy bộ kiểm thử tự động Phase 1 & Phase 2 (8 test cases)
python -m pytest labs/lab1_rl_foundations/tests/test_phase2_audit.py -v
```

---

## Phụ lục A · Mô tả 5W1H cho từng chỉ số

| Chỉ số | Giải thích 5W1H (What / How / Why) |
| :--- | :--- |
| `lam` ($\lambda$) | **What**: Số mẫu kỳ vọng trên mỗi cặp $(s, a)$. **How**: $\lambda = N / (2 N_B^4)$. **Why**: Biến điều khiển duy nhất quyết định độ phủ Poisson và phương sai ước lượng. |
| `Coverage (%)` | **What**: Phần trăm cặp $(s, a)$ có $N(s, a) \ge 1$. **How**: `100 * count(n_sa > 0) / (2 * NB^4)`. **Why**: Đo mức độ trống rỗng của bảng chuyển trạng thái. |
| `Coverage theory (%)` | **What**: Độ phủ kỳ vọng dưới lấy mẫu đều độc lập. **How**: $100 \cdot (1 - e^{-\lambda})$. **Why**: Kiểm chứng tính ngẫu nhiên đều và cho công thức nội suy ngân sách mẫu $N$. |
| `n_min` & `SE_worst` | **What**: Số mẫu nhỏ nhất trong toàn bộ $2 N_B^4$ cặp và cận trên sai số chuẩn xác suất chuyển tại cặp kém nhất. **How**: `SE_worst = 0.5 / sqrt(n_min)` (bằng `N/A` nếu `n_min = 0`). **Why**: Phát hiện điểm yếu đuôi mà trung bình `SE_mean` che khuất. |
| `nnz` | **What**: Tổng số chuyển tiếp $(s, a, s')$ khác 0 trong hai ma trận CSR. **How**: `counts_a0.nnz + counts_a1.nnz`. **Why**: Đo chi phí bộ nhớ và chi phí quét Bellman ở Phase 3. |
| `Model Random (10k ep)` | **What**: Độ dài trung bình ± SD của `10,000` episodes Random chạy thuần trong $\hat{P}$. **How**: Lấy mẫu theo CDF từng hàng CSR từ khởi tạo `U[-0.05, 0.05]^4`. **Why**: Đo độ trung thực động lực học đa bước mà không cần DP. |
| `Wasserstein-1` & `KS` | **What**: Khoảng cách phân phối giữa `10,000` episodes thật và `10,000` episodes mô hình. **How**: `scipy.stats.wasserstein_distance` và `scipy.stats.ks_2samp`. **Why**: Định lượng sai lệch toàn phân phối (không chỉ riêng giá trị trung bình). |
| `unseen_stop (%)` | **What**: Phần trăm episode mô hình bị dừng cưỡng bức vì rơi vào cặp $(s, a)$ có $N(s, a) = 0$. **How**: `100 * unseen_stops / num_episodes`. **Why**: Chỉ báo trực tiếp khi lưới quá mịn so với ngân sách mẫu $N$. |

---

## Phụ lục B · Bảng thuật ngữ ngắn

- **Sample (mẫu transition):** Một bộ 5 phần tử $(s, a, r, s', \text{terminated})$ sinh ra từ 1 bước mô phỏng vật lý.
- **Mixed-Radix Indexing:** Công thức nén bộ chỉ số đa chiều $(i_x, i_{\dot{x}}, i_\theta, i_{\dot{\theta}})$ thành một chỉ số nguyên `state_id` duy nhất `0 .. NB^4 - 1`.
- **Absorbing Terminal State (`TERM`):** Trạng thái nhân tạo ở chỉ số `NB^4` thu nhận mọi bước chuyển có `terminated=True`, tách bạch rạch ròi trạng thái thất bại với các ô biên hợp lệ.
- **CSR (Compressed Sparse Row):** Định dạng lưu ma trận thưa chỉ lưu các phần tử khác 0 theo hàng, tối ưu tốc độ tra cứu và nhân ma trận-vector.
- **Discretization Error vs Sampling Error:** Sai số rời rạc hóa phát sinh khi nhiều trạng thái liên tục khác nhau bị gộp chung một ô bin (giảm khi tăng `NB`); sai số lấy mẫu phát sinh khi số mẫu trên mỗi cặp $(s, a)$ quá ít (tăng nhanh theo $N_B^4$ khi cố định $N$).
