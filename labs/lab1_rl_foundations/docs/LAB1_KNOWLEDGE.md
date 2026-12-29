# Kiến thức Tối thiểu để hiểu Lab 1 — Nền tảng RL, MDP & Dynamic Programming (`LAB1_KNOWLEDGE.md`)

- **Motivation/Background**: Lab 1 kết hợp nhiều khái niệm nền tảng cùng lúc (vòng tương tác Agent–Environment trên Gymnasium, mô hình hóa MDP, rời rạc hóa không gian liên tục, ước lượng bảng xác suất thưa CSR, và Dynamic Programming) khiến người đọc lần đầu dễ bị quá tải nếu mở ngay báo cáo thực nghiệm chi tiết hoặc mã nguồn.
- **Purpose**: Cô đọng bộ kiến thức tối thiểu, độc lập và bám sát mã nguồn/số liệu Lab 1 để bất kỳ thành viên nào chỉ cần đọc riêng tài liệu này cũng hiểu rõ bản chất, luồng xử lý 3 phase và kết quả của Lab 1.
- **Overview Pipeline**: Tóm tắt thuật ngữ RL tối thiểu & khác biệt với Deep Learning → ánh xạ `CartPole-v1` & `MountainCar-v0` sang MDP (Phase 1) → rời rạc hóa & ước lượng $(\hat{P},\hat{R})$ dạng CSR (Phase 2) → lập kế hoạch bằng Dynamic Programming `VI`/`PI-iter`/`PI-spsolve` & đánh giá trên môi trường thật (Phase 3).
- **Detailed Plan**: §1 Thuật ngữ RL tối thiểu cho Lab 1; §2 RL khác Deep Learning ở đâu; §3 Hai môi trường Lab 1 dưới góc nhìn MDP (Phase 1); §4 Rời rạc hóa & dựng model thực nghiệm (Phase 2); §5 Ba thuật toán Dynamic Programming (Phase 3); §6 Luồng Lab 1, kết quả đánh giá & trả lời nhanh Mục 5; §7 Những điểm dễ nhầm trong Lab 1.
- **References**: [Lab1.pdf](../../../docs/assignments/Lab1.pdf), [REQUIREMENT.md](REQUIREMENT.md), [README.md](../README.md), [PHASE1_REPORT.md](phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](phases/PHASE2_REPORT.md), [PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [QUESTIONS.md](QUESTIONS.md), [FINAL_REPORT.md](reports/FINAL_REPORT.md), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md), [RESULTS_REPORTING.md](../../../agents/rules/RESULTS_REPORTING.md).
- **Created**: 2026-12-21T11:40:00+07:00
- **Last Updated**: 2026-12-21T11:40:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Thuật ngữ RL tối thiểu cho Lab 1](#1-thuật-ngữ-rl-tối-thiểu-cho-lab-1)
- [2. RL khác Deep Learning ở đâu](#2-rl-khác-deep-learning-ở-đâu)
- [3. Hai môi trường Lab 1 dưới góc nhìn MDP (Phase 1)](#3-hai-môi-trường-lab-1-dưới-góc-nhìn-mdp-phase-1)
- [4. Rời rạc hóa và dựng model từ samples (Phase 2)](#4-rời-rạc-hóa-và-dựng-model-từ-samples-phase-2)
- [5. Ba thuật toán Dynamic Programming (Phase 3)](#5-ba-thuật-toán-dynamic-programming-phase-3)
- [6. Luồng Lab 1, đánh giá thật & trả lời nhanh Mục 5](#6-luồng-lab-1-đánh-giá-thật--trả-lời-nhanh-mục-5)
- [7. Những điểm dễ nhầm trong Lab 1](#7-những-điểm-dễ-nhầm-trong-lab-1)

---

## 1. Thuật ngữ RL tối thiểu cho Lab 1

### Khung bài toán

| Thuật ngữ | Ý nghĩa (gắn với Lab 1) |
| :--- | :--- |
| Agent / Environment | Bộ ra quyết định / môi trường Gymnasium (`CartPole-v1`, `MountainCar-v0`) |
| State $s$, Action $a$, Reward $r$ | Vector trạng thái, hành động rời rạc, phần thưởng tức thời mỗi bước |
| Transition $P(s' \mid s,a)$ | Xác suất chuyển từ trạng thái $s$ sang $s'$ khi chọn hành động $a$ |
| Episode | Một ván chơi từ `env.reset()` đến khi `terminated` hoặc `truncated` |
| Terminated / Truncated | Kết thúc theo luật bài toán (gậy đổ / chạm cờ) / bị cắt do hết giới hạn bước (`500` hoặc `200`) |
| MDP $(S,A,P,R,\gamma)$ | Khung toán học mô tả bài toán ra quyết định tuần tự |
| Discount $\gamma$ | Hệ số chiết khấu phần thưởng tương lai (Lab 1 dùng $\gamma = 0.99$) |

### Mục tiêu & phương trình

| Thuật ngữ | Ý nghĩa |
| :--- | :--- |
| Return $G_t=\sum_k \gamma^k r_{t+k}$ | Tổng phần thưởng chiết khấu từ bước $t$ |
| Policy $\pi(a \mid s)$ | Quy tắc chọn action (trong Lab 1 Phase 3 là bảng tất định $\pi[s] \in \{0,1\}$) |
| Value $V^\pi(s)$ | Return kỳ vọng từ $s$ khi đi theo $\pi$ |
| Q-value $Q^\pi(s,a)$ | Return kỳ vọng khi làm $a$ ở $s$ rồi tiếp tục theo $\pi$ |
| Optimal $V^*, Q^*, \pi^*$ | Hàm giá trị và chính sách tối ưu nhất trên MDP đã dựng |

- **Bellman expectation / optimality:** biểu diễn $V(s)$ qua $V(s')$ của trạng thái kế tiếp.
- **Backup:** cập nhật giá trị của **một** state.
- **Sweep:** một lượt duyệt qua **toàn bộ** tập state $S$ (mỗi state backup một lần).
- **Contraction:** tính chất co với hệ số $\gamma < 1$ giúp lặp Bellman luôn hội tụ về nghiệm duy nhất.
- **Model-based Planning vs Learning:** Lab 1 dùng **model-based planning** — ước lượng $(\hat{P},\hat{R})$ trước rồi chạy **Dynamic Programming (DP)** trên bảng, khác với model-free learning (Q-learning/DQN ở các lab sau) học trực tiếp từ tương tác.

---

## 2. RL khác Deep Learning ở đâu

| Tiêu chí | Deep Learning | Reinforcement Learning |
| :--- | :--- | :--- |
| Dữ liệu | Dataset cố định, có nhãn | Tự sinh từ tương tác (hoặc lấy mẫu từ simulator), không có nhãn đúng |
| Tín hiệu học | Loss so với label | Reward (thưa, trễ) |
| Phân phối dữ liệu | Cố định (i.i.d.) | Đổi theo policy (non-stationary) |
| Vấn đề cốt lõi | Overfit / generalize | Credit assignment, exploration |
| Đánh giá | Accuracy trên test set | Return trung bình trên nhiều episode |
| Hội tụ | Loss giảm | Return tăng (hoặc trong DP: $\max|\Delta V| \to 0$) |

**Ánh xạ nhanh:** Dataset → Environment · Model $f_\theta(x)$ → Policy $\pi(s)$ · Loss → Bellman residual $\max|\Delta V|$ · Test accuracy → Mean episodic return.

---

## 3. Hai môi trường Lab 1 dưới góc nhìn MDP (Phase 1)

Triển khai khảo sát & Random Agent nằm ở [phase1_random_baseline.py](../legacy/phase1_random_baseline.py) và báo cáo tại [PHASE1_REPORT.md](phases/PHASE1_REPORT.md):

| Môi trường | State $s$ | Action $A$ | Reward $r$ | Terminated | Truncated | Random Baseline (`200` ep, `seed=42`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`CartPole-v1`** *(trọng tâm Phase 2–3)* | $s=[x,\dot{x},\theta,\dot{\theta}]\in\mathbb{R}^4$ (liên tục) | $\{0,1\}$ (đẩy trái / phải) | $+1$ mỗi bước | $\|x\|>2.4$ hoặc $\|\theta\|>12^\circ$ | `500` bước | `23.77 ± 14.05` *(10k ep chuẩn: `22.26 ± 11.92`)* |
| **`MountainCar-v0`** *(khảo sát Phase 1)* | $s=[\text{pos},\text{vel}]\in\mathbb{R}^2$ (liên tục) | $\{0,1,2\}$ (trái / thả trôi / phải) | $-1$ mỗi bước | $\text{pos}\ge 0.5$ và $\text{vel}\ge 0$ | `200` bước | `-200.00 ± 0.00` (`0/200` chạm cờ) |

- **Vì sao `CartPole-v1` không phải MDP hữu hạn / chưa áp DP trực tiếp:** không gian trạng thái liên tục (vô hạn điểm), còn DP dạng bảng yêu cầu duyệt tập hữu hạn $s \in S$ và cần tường minh bảng $P(s'\mid s,a)$ (đang ẩn trong bộ mô phỏng vật lý).
- **Kết luận Phase 1:** Random Agent không học và không hội tụ — cần chính sách có học/lập kế hoạch.

---

## 4. Rời rạc hóa và dựng model từ samples (Phase 2)

Triển khai nằm ở [model_audit.py](../legacy/model_audit.py), [run_phase2_audit.py](../legacy/run_phase2_audit.py) và báo cáo tại [PHASE2_REPORT.md](phases/PHASE2_REPORT.md) *(tuyệt đối chưa chạy DP/VI ở Phase 2)*.

### Rời rạc hóa không gian trạng thái

1. **Cắt biên hữu hạn (`clip`):** vì $\dot{x}, \dot{\theta}$ trong Gymnasium có biên lý thuyết $\pm\infty$, Lab 1 chọn hộp thực tế `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]` (giá trị vượt biên được ép vào bin ngoài cùng).
2. **Chia bin & đánh chỉ số:** chia mỗi chiều thành $NB$ bins đều nhau, nén mixed-radix (`np.ravel_multi_index`) thành $NB^4$ trạng thái thường `0 .. NB^4 - 1`, cộng thêm 1 trạng thái hấp thụ **`TERM = NB^4`** (nơi $V(\text{TERM})=0$).
3. **Trade-off khi tăng $NB$:** $S = NB^4$ tăng theo lũy thừa bậc 4 → sai số gộp ô (**bias / aliasing**) giảm, nhưng số mẫu trên mỗi cặp $(s,a)$ giảm nhanh (**variance tăng**, phát sinh ô trống, tăng `nnz` và thời gian sweep DP).

### Ước lượng model thực nghiệm (Empirical MDP / MLE)

$$\hat{P}(s' \mid s,a)=\frac{\text{count}(s,a,s')}{\text{count}(s,a)},\qquad \hat{R}(s,a)=\frac{1}{\text{count}(s,a)}\sum r$$

- **Quy trình:** thu `500,000` mẫu chuyển trạng thái $(s,a,r,s',\text{terminated})$ lấy mẫu đồng đều (uniform) → rời rạc hóa → đếm tần suất → lưu dưới dạng ma trận thưa CSR theo từng action (`counts_a0`, `counts_a1`, `n_sa`).
- **Quy luật độ phủ Poisson:** với $\lambda = N / (2\cdot NB^4)$, độ phủ lý thuyết là $1 - e^{-\lambda}$ (cần $\lambda \ge 5$ để phủ $\approx 99.3\%$, $\lambda \ge 25$ để hầu như không còn ô trống).
- **Quy ước cặp chưa thăm (`unseen`, $n(s,a)=0$):** gán chuyển bảo thủ sang `TERM` với $P=1, R=0$ để tránh DP ảo tưởng điểm cao và giữ tổng mỗi hàng của $\hat{P}$ bằng `1.0`.
- **Chốt từ thực nghiệm Phase 2 (`500k` mẫu):**
  - **`NB = 10`** ($S=10{,}000, \lambda=25.0$): phủ **`100.00%`**, an toàn nhất.
  - **`NB = 14`** ($S=38{,}416, \lambda=6.51$): phủ **`99.86%`** (`110` cặp unseen = `0.143%`), lưới mịn hơn để đối chiếu song song.
  - **Loại `NB = 18`** ($S=104{,}976, \lambda=2.38$): độ phủ tụt còn `90.75%`, `81.8%` rollout trong model dừng sớm do đụng cặp unseen.

---

## 5. Ba thuật toán Dynamic Programming (Phase 3)

> DP **không dùng samples trực tiếp** và **không chơi thêm episode**: samples chỉ dùng một lần ở Phase 2 để dựng $(\hat{P},\hat{R})$; sang Phase 3, DP chạy hoàn toàn trên ma trận CSR read-only đó (**model-based planning**).

Triển khai nằm ở [phase3_dp_core.py](../legacy/phase3_dp_core.py), [run_phase3_dp.py](../legacy/run_phase3_dp.py) và báo cáo chi tiết tại [PHASE3_REPORT.md](phases/PHASE3_REPORT.md).

### Value Iteration (VI)

$$V_{k+1}(s)=\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V_k(s')\big]$$

$$\pi(s)=\arg\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V(s')\big]$$

Dừng khi $\max_s|V_{k+1}(s)-V_k(s)|<\varepsilon$ (Lab 1: $\gamma=0.99, \varepsilon=10^{-6}$). Vector hóa: $Q(\cdot,a)=\hat{R}(\cdot,a)+\gamma\hat{P}_a V$, $V=\max_a Q$, luôn giữ $V(\text{TERM})=0$.

### Policy Evaluation (PE)

- **Lặp (`PI-iter`):** $V_{k+1}(s)=\sum_{s'}\hat{P}(s' \mid s,\pi(s))\big[\hat{R}(s,\pi(s))+\gamma V_k(s')\big]$, dừng khi $\max_s|\Delta V|<\varepsilon_{\text{eval}}$ (`1e-7`).
- **Giải hệ tuyến tính trực tiếp (`PI-spsolve`):** $V^\pi=R_\pi+\gamma P_\pi V^\pi\;\Rightarrow\;(I-\gamma P_\pi)V^\pi=R_\pi$ (dùng `scipy.sparse.linalg.spsolve`).

### Policy Iteration (PI)

Lặp 2 bước: **(1) Evaluation** (tính $V^\pi$ bằng `PI-iter` hoặc `PI-spsolve`) → **(2) Improvement** ($\pi'(s)=\arg\max_a Q(s,a)$), dừng khi $\pi'=\pi$ (`0` state đổi action).

### So sánh lý thuyết & thực đo trong Lab 1 (`NB = 10`, $S = 10{,}000$)

| Thuật toán | Bản chất | Vòng ngoài | Tổng sweep | Thời gian thực (`3` runs) | Peak RSS RAM | Nhận xét cốt lõi |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`VI`** | Tiệm cận, 1 sweep Bellman optimality/vòng | `969` | `969` | **`0.905s`** | **`126.1 MB`** | Nhanh nhất & nhẹ RAM nhất |
| **`PI-iter`** | Chính xác hữu hạn vòng ngoài, PE lặp | **`8`** | `4,676` | `1.015s` | `129.4 MB` | Gần sát `VI` vì 1 sweep PE chỉ nhân 1 ma trận $P_\pi$ |
| **`PI-spsolve`** | Chính xác cấp float64, PE giải hệ LU | **`8`** | `8` solves | `10.10s` *(lên `120.2s` ở `NB=14`)* | `227.3 MB` *(lên `516.5 MB` ở `NB=14`)* | Chậm & ngốn RAM nhất do **LU fill-in** trên lưới 4D |

*Ghi chú:* `VI` là trường hợp đặc biệt của `PI` khi bước Policy Evaluation chỉ chạy đúng `1` sweep (modified policy iteration).

---

## 6. Luồng Lab 1, đánh giá thật & trả lời nhanh Mục 5

### Luồng chạy tổng thể từ Phase 1 đến Phase 3

```text
Phase 1: Khảo sát CartPole-v1 & MountainCar-v0 → Random Agent baseline
   ↓
Phase 2: 500k uniform samples → clip + StateDiscretizer → đếm CSR (P̂, R̂) + kiểm định Q1/Q2
   ↓
Phase 3: Nạp read-only CSR → giải VI / PI-iter / PI-spsolve → lấy bảng π*
   ↓
Đánh giá env thật: obs → clip → StateDiscretizer → state_id → π*[state_id] → action (100 ep)
```

*(Ngoài pipeline CSR Phase 3 ở [run_phase3_dp.py](../legacy/run_phase3_dp.py), Lab 1 còn có bộ Study 3-seed song song tại [run_study.py](../legacy/run_study.py) và [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md).)*

### Kết quả đánh giá trên `CartPole-v1` thật (Mục 4.5)

- **`NB = 10` (`100` ep, `seed=42`):** $\pi_{\text{DP}}$ đạt **`329.23 ± 114.11`** (`14.8×` Random `22.26 ± 11.92`, `min=157`, `17%` chạm trần `500`), **`0/100` ván đổ gậy**; toàn bộ `83/83` ván dừng sớm do xe trôi biên $|x|\ge 2.4$ vì dữ liệu Phase 2 lấy mẫu đồng đều (không tập trung quanh quỹ đạo cân bằng) và bin trục $x$ rộng `0.48 m`.
- **`NB = 14` (`100` ep, `seed=42`):** đạt `325.32 ± 119.64` — **không cao hơn `NB = 10`** dù tốn thời gian hơn `4.7×–11.9×`, vì cố định `500k` mẫu làm mật độ mẫu trên quỹ đạo thật tụt ~`4×` (`25.6 → 6.2` mẫu/cặp) và làm `21.98%` state bão hòa ảo ở $V \approx 100$.

### Trả lời nhanh 5 câu hỏi bản chất Mục 5

1. **DP có cần model không?** Có — DP bắt buộc phải có $(P, R)$.
2. **Vì sao phải ước lượng $\hat{P}$?** Vì DP tính kỳ vọng $\sum_{s'} P(s'\mid s,a)[\dots]$ trong khi Gymnasium chỉ là simulator hộp đen, không cung cấp bảng $P$.
3. **100,000 states còn khả thi không?** Còn khả thi nếu $\hat{P}$ thưa và dùng phương pháp lặp (`VI` / `PI-iter`); giải hệ trực tiếp (`PI-spsolve` / $O(S^3)$) không khả thi do LU fill-in bùng nổ RAM và thời gian.
4. **Vì sao DP khó với continuous state?** Không thể liệt kê vô hạn trạng thái vào bảng; bắt buộc rời rạc hóa (dính curse of dimensionality $NB^d$) hoặc chuyển sang function approximation (DQN, Actor-Critic).
5. **Ưu & nhược điểm lớn nhất của DP:** *Ưu:* có đảm bảo hội tụ toán học, không cần tương tác thêm với env trong lúc giải. *Nhược:* phụ thuộc độ chính xác của model $(\hat{P},\hat{R})$ và không mở rộng được khi số chiều trạng thái lớn.

*(Xem thêm 12 câu hỏi vấn đáp phản biện bám sát số liệu tại [QUESTIONS.md](QUESTIONS.md) và bảng tổng hợp 3 phase tại [FINAL_REPORT.md](reports/FINAL_REPORT.md).)*

---

## 7. Những điểm dễ nhầm trong Lab 1

- **Dùng đúng `StateDiscretizer` & `bounds` lúc đánh giá:** đem $\pi^*$ chạy trên `CartPole-v1` thật bắt buộc phải clip và chia bin giống hệt lúc Phase 2 dựng $(\hat{P},\hat{R})$; lệch biên hoặc lệch `NB` làm tra sai hoàn toàn `state_id`.
- **`Truncated ≠ Terminated`:** chỉ đặt $V=0$ tại trạng thái hấp thụ `TERM` (`terminated=True`), tuyệt đối không gán thất bại cho ván đạt trần `500` bước (`truncated=True`).
- **DP không có learning curve theo episode:** đồ thị hội tụ của DP là đường $\max|\Delta V|$ theo số sweep ([convergence.png](../experiments/phase3_dp/plots/nb_10/convergence.png)), không phải reward theo episode.
- **Khuếch đại sai số ngưỡng dừng:** với $\gamma = 0.99$, sai số còn lại khi dừng có thể khuếch đại tới $\frac{\gamma}{1-\gamma}=99\times$; đó là lý do Lab 1 siết $\varepsilon_{\text{eval}}=10^{-7}$ khi kiểm tra chéo `PI-iter` vs `PI-spsolve`.
- **Quản trị hiện vật theo quy tắc repo:** các tệp nhị phân lớn (`.npz`, `.pt`) và thư mục `runs/` bị chặn bởi `.gitignore`; chỉ lưu bảng nhẹ (`.json`, `.csv`), biểu đồ (`.png`) và tài liệu 5W1H trong `experiments/*/results/` theo [LOGGING_CHECKPOINT_RULES.md](../../../agents/rules/LOGGING_CHECKPOINT_RULES.md) và [RESULTS_REPORTING.md](../../../agents/rules/RESULTS_REPORTING.md).
