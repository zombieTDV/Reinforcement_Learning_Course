# Lab 1 — Báo Cáo Tổng Hợp: MDP & Dynamic Programming (`FINAL_REPORT.md`)

- **Motivation/Background**: Cung cấp phiên bản Markdown chuẩn hóa, ngắn gọn và trực quan tương ứng hoàn toàn với [FINAL_REPORT_SLIDE.html](../presentation/FINAL_REPORT_SLIDE.html) để người chấm bài và thành viên đọc trực tiếp ngay trên GitHub / IDE mà vẫn giữ trọn số liệu, biểu đồ, bảng so sánh và đường dẫn video demo của Phase 1–3.
- **Purpose**: Trả lời trực diện, ngắn gọn, dễ hiểu toàn bộ câu hỏi trong [REQUIREMENT.md](../REQUIREMENT.md) dựa trên kết quả thực nghiệm Phase 1 – Phase 3 (`CartPole-v1` & `MountainCar-v0`, `seed = 42`).
- **Overview Pipeline**: Tổng hợp trực tiếp từ các hiện vật đã nghiệm thu ở [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](../phases/PHASE2_REPORT.md), [PHASE3_REPORT.md](../phases/PHASE3_REPORT.md) và ánh xạ đầy đủ nguồn/đích tại [INPUT_OUTPUT.md](../INPUT_OUTPUT.md).
- **Detailed Plan**: Tổng quan KPI · §1 Cài đặt thư viện · §2 Môi trường `CartPole-v1` & `MountainCar-v0` (HUD & Video demo) · §3 Random Agent · §4 MDP & Dynamic Programming (`4.1` Bins · `4.2` Samples · `4.3` MDP · `4.4` DP: Thuật toán & Đánh giá) · §5 Phân tích bản chất thuật toán (5 câu trọng tâm).
- **References**: [REQUIREMENT.md](../REQUIREMENT.md), [config_lab1_csr.yaml](../../configs/config_lab1_csr.yaml), [basic_gym_pipeline.py](../../legacy/demo/basic_gym_pipeline.py), [demo_cartpole_dp_inference.py](../../legacy/demo/demo_cartpole_dp_inference.py), [infographic/DP_FLOW/CONTENT.md](../infographic/DP_FLOW/CONTENT.md), [infographic/MDP_result/CONTENT.md](../infographic/MDP_result/CONTENT.md), [infographic/DP_OUTPUT/CONTENT.md](../infographic/DP_OUTPUT/CONTENT.md), [FINAL_REPORT_SLIDE.html](../presentation/FINAL_REPORT_SLIDE.html), [INPUT_OUTPUT.md](../INPUT_OUTPUT.md), [QUESTIONS.md](../QUESTIONS.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](../phases/PHASE2_REPORT.md), [PHASE3_REPORT.md](../phases/PHASE3_REPORT.md), [01_lab1_foundations_walkthrough.ipynb](../../notebooks/01_lab1_foundations_walkthrough.ipynb), [RESULTS_REPORTING.md](../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T13:28:00+07:00
- **Last Updated**: 2026-12-27T22:25:00+07:00

`[STATUS: COMPLETED]`

---

> **Bản Slide thuyết trình trực quan:** [FINAL_REPORT_SLIDE.html](../presentation/FINAL_REPORT_SLIDE.html) · **Bản đồ Input → Output & Chỉ mục Artifact:** [INPUT_OUTPUT.md](../INPUT_OUTPUT.md) · **12 câu hỏi vấn đáp:** [QUESTIONS.md](../QUESTIONS.md) · **Walkthrough Notebook:** [01_lab1_foundations_walkthrough.ipynb](../../notebooks/01_lab1_foundations_walkthrough.ipynb)

## Table of Contents

- [Tổng quan chỉ số chính (KPI Overview)](#tổng-quan-chỉ-số-chính-kpi-overview)
- [Mục tiêu Lab 1](#mục-tiêu-lab-1)
- [1. Cài đặt thư viện](#1-cài-đặt-thư-viện)
- [2. Môi trường CartPole-v1 & MountainCar-v0](#2-môi-trường-cartpole-v1--mountaincar-v0)
- [3. Random Agent & Quy trình RL (200 ván, seed = 42)](#3-random-agent--quy-trình-rl-200-ván-seed--42)
- [4. MDP & Dynamic Programming cho CartPole-v1](#4-mdp--dynamic-programming-cho-cartpole-v1)
  - [4.1. Rời rạc hóa trạng thái — Bins (State Discretization)](#41-rời-rạc-hóa-trạng-thái--bins-state-discretization)
  - [4.2. Thu thập & Kiểm định Samples (Config & Result — 500,000 bước, seed = 42)](#42-thu-thập--kiểm-định-samples-config--result--500000-bước-seed--42)
  - [4.3. Mô hình hóa & Xây dựng Mô hình MDP (P 3D · R 2D · CSR)](#43-mô-hình-hóa--xây-dựng-mô-hình-mdp-p-3d--r-2d--csr)
  - [4.4. Dynamic Programming: Thuật toán (VI vs PI) & Đánh giá vs Random Agent](#44-dynamic-programming-thuật-toán-vi-vs-pi--đánh-giá-vs-random-agent)
    - [4.4.1. Thuật toán Value Iteration vs Policy Iteration](#441-thuật-toán-value-iteration-vs-policy-iteration)
    - [4.4.2. Đánh giá & So sánh Policy DP vs Random Agent (CartPole-v1 thật, 100 ván)](#442-đánh-giá--so-sánh-policy-dp-vs-random-agent-cartpole-v1-thật-100-ván)
- [5. Phân tích bản chất thuật toán (5 câu trọng tâm)](#5-phân-tích-bản-chất-thuật-toán-5-câu-trọng-tâm)

---

## Tổng quan chỉ số chính (KPI Overview)

> **5W1H — Báo cáo Tổng hợp Lab 1 (`seed = 42`, CPU Windows)**
> - **What**: Các chỉ số kết quả cốt lõi xuyên suốt Phase 1 (Random Agent), Phase 2 (Model-Based MDP 500k mẫu), và Phase 3 (VI / PI-iter / PI-spsolve & đánh giá trên `CartPole-v1` thật).
> - **Why**: Trả lời ngắn gọn, định lượng toàn bộ yêu cầu Mục 1–5 trong [REQUIREMENT.md](../REQUIREMENT.md).
> - **When**: Tổng hợp từ hiện vật đã nghiệm thu ngày `2026-12-15` đến `2026-12-21`.
> - **Where**: Hiện vật nguồn tại [random_baseline/results/README.md](../../experiments/random_baseline/results/README.md), [phase2_model_audit/results/README.md](../../experiments/phase2_model_audit/results/README.md), [phase3_dp/results/README.md](../../experiments/phase3_dp/results/README.md); xem bản đồ chi tiết tại [INPUT_OUTPUT.md](../INPUT_OUTPUT.md).
> - **Who**: Nhóm Lab 1 — phục vụ thuyết trình, vấn đáp và chấm điểm học phần.
> - **How**: Tái lập bằng CLI Phase 1–3 (`seed = 42`, `γ = 0.99`, `ε = 1e-6`, `ε_eval = 1e-7`, 3 subprocess độc lập đo Peak RSS).

| Random Baseline | Mô hình MDP (10 bins) | DP Nhanh & Nhẹ nhất | Chiến lược DP (10 bins) |
| :---: | :---: | :---: | :---: |
| **`22.3 ± 11.9`**<br>CartPole (10k ván) · MountainCar: `-200` | **`Phủ 100%`**<br>500k mẫu · TB 25 mẫu/cặp · ít nhất 9 mẫu | **`VI: 0.905s`**<br>126.1 MB vs giải trực tiếp 120.2s (14 bins) | **`329.2 ± 114.1`**<br>Gấp 14.8× Random · 0/100 ván đổ gậy |

---

## Mục tiêu Lab 1

- Hiểu mô hình Agent–Environment
- Làm việc với thư viện Gymnasium
- Phân tích State – Action – Reward – Episode
- Xây dựng Random Agent
- Hiểu cách mô hình hóa bài toán thành MDP
- Áp dụng Dynamic Programming trên MDP rời rạc

---

## 1. Cài đặt thư viện

`Python 3.13.14` · `gymnasium 1.4.0` · `numpy 2.5.1` · `matplotlib 3.11.0` · `scipy 1.18.0` · `psutil 7.2.2` · `pygame 2.6.1`

---

## 2. Môi trường CartPole-v1 & MountainCar-v0

| Thuộc tính | `CartPole-v1` | `MountainCar-v0` |
| :--- | :--- | :--- |
| **Trạng thái quan sát** | Vector **1D gồm 4 phần tử** (`shape (4,)`, số thực liên tục): vị trí xe, tốc độ xe, góc gậy, tốc độ nghiêng | Vector **1D gồm 2 phần tử** (`shape (2,)`, số thực liên tục): vị trí xe, tốc độ xe |
| **Hành động (Action)** | Rời rạc 2 lựa chọn: `0` (Đẩy trái), `1` (Đẩy phải) | Rời rạc 3 lựa chọn: `0` (Trái), `1` (Thả trôi), `2` (Phải) |
| **Điểm thưởng / bước** | `+1` mỗi bước giữ được gậy (tối đa `500`) | `-1` mỗi bước chưa lên tới cờ (tối thiểu `-200`) |
| **Điều kiện kết thúc** | Xe ra quá `±2.4` hoặc gậy nghiêng quá `±12°`, hoặc hết `500` bước | Xe lên tới cờ (vị trí `≥ 0.5`), hoặc hết `200` bước |

### Luồng code Gymnasium cơ bản nhất

*(Chuẩn Gymnasium trả cố định `5` giá trị ở `env.step(action)` — bản đầy đủ có cửa sổ hiển thị tại [basic_gym_pipeline.py](../../legacy/demo/basic_gym_pipeline.py).)*

```python
import gymnasium as gym

# 1. Tạo môi trường (đổi sang "MountainCar-v0" nếu chạy bài xe leo núi)
env = gym.make("CartPole-v1")

# 2. Xem không gian trạng thái (observation) & hành động (action)
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# 3. Vòng lặp 1 episode: reset -> chọn action -> env.step -> kiểm tra kết thúc
obs, info = env.reset(seed=42)
steps, total_reward = 0, 0.0
while True:
    action = env.action_space.sample()                            # Lấy action ngẫu nhiên từ action_space
    obs, reward, terminated, truncated, info = env.step(action)   # Trả 5 giá trị (Gymnasium chuẩn mới)
    steps += 1
    total_reward += float(reward)
    if terminated or truncated:                                   # 1 trong 2 cờ True -> kết thúc episode
        break

print(f"Kết thúc sau {steps} bước | Tổng reward: {total_reward:.0f} | terminated={terminated}, truncated={truncated}")

# 4. Đóng môi trường
env.close()
```

### Ảnh mẫu HUD & Video demo trực quan

![Demo CartPole-v1 (demo_cartpole_hud.py): hiển thị trực tiếp 4 thông số state & điều kiện thua](../../experiments/random_baseline/plots/cartpole_hud_demo.png)

![Demo MountainCar-v0 (demo_mountaincar_hud.py): hiển thị trực tiếp vị trí, tốc độ & đích cờ](../../experiments/random_baseline/plots/mountaincar_hud_demo.png)

- **CartPole-v1 (terminated / no truncate):** Demo: [`../experiments/random_baseline/media/cart_poly_no_truncate.mp4`](../../experiments/random_baseline/media/cart_poly_no_truncate.mp4)
- **CartPole-v1 (truncate tại 500 bước):** Demo: [`../experiments/random_baseline/media/cart_poly_truncate.mp4`](../../experiments/random_baseline/media/cart_poly_truncate.mp4)
- **CartPole-v1 (HUD cấu hình 3 chế độ `default` / `relaxed` / `no_truncate` — [demo_cartpole_hud_config_terminate.py](../../legacy/demo/demo_cartpole_hud_config_terminate.py)):** Demo: [`../experiments/random_baseline/media/cartpole_config_terminate.mp4`](../../experiments/random_baseline/media/cartpole_config_terminate.mp4)
- **MountainCar-v0 (truncate & no truncate):** Demo: [`../experiments/random_baseline/media/mountain_car_truncate.mp4`](../../experiments/random_baseline/media/mountain_car_truncate.mp4) *(riêng MountainCar: `no truncate = truncate` vì dễ nhìn)*
- **MountainCar-v0 (HUD cấu hình 3 chế độ `default` / `relaxed` / `no_truncate` — [demo_mountain_car_hud_config_terminate.py](../../legacy/demo/demo_mountain_car_hud_config_terminate.py)):** Demo: [`../experiments/random_baseline/media/mountain_car_config_terminate.mp4`](../../experiments/random_baseline/media/mountain_car_config_terminate.mp4)

### Trả lời 5 câu hỏi khảo sát (Mục 2)

1. **Observation có bao nhiêu chiều?** **`CartPole-v1`:** vector **1D gồm 4 phần tử** (`shape (4,)` — vị trí xe, tốc độ xe, góc gậy, tốc độ nghiêng). **`MountainCar-v0`:** vector **1D gồm 2 phần tử** (`shape (2,)` — vị trí và tốc độ xe).
2. **State space liên tục hay rời rạc?** **Liên tục** ở cả 2 môi trường vì các thông số là số thực thay đổi mượt, không đếm được thành từng giá trị rời rạc.
3. **Action space rời rạc hay liên tục?** **Rời rạc**: CartPole có `2` nút bấm (trái/phải), MountainCar có `3` nút bấm (trái/giữ/phải).
4. **Reward được tính như thế nào?** CartPole cộng `+1` mỗi bước chưa thua (giữ càng lâu điểm càng cao). MountainCar trừ `-1` mỗi bước để ép xe leo tới đích càng sớm càng tốt.
5. **Khi nào episode kết thúc?** Khi **kết thúc tự nhiên** (CartPole: xe vượt biên `±2.4` hoặc gậy đổ quá `±12°`; MountainCar: xe chạm cờ ở vị trí `≥ 0.5`) hoặc **hết giới hạn thời gian** (`500` bước ở CartPole, `200` bước ở MountainCar).

---

## 3. Random Agent & Quy trình RL (200 ván, seed = 42)

| Môi trường | Điểm TB ± độ lệch (200 ván) | Thấp nhất / Cao nhất | 100 ván đầu → 100 ván sau | Tỉ lệ hoàn thành |
| :--- | :---: | :---: | :---: | :---: |
| **`CartPole-v1`** | **`23.76 ± 14.05`** *(đo 10k ván: `22.26 ± 11.92`)* | `9 / 91` | `25.22 → 22.31` | `0% (0/200)` |
| **`MountainCar-v0`** | **`-200.00 ± 0.00`** | `-200 / -200` | `-200.00 → -200.00` | `0% (0/200)` |

![CartPole-v1: điểm trung bình đi ngang quanh ~23, không hề cải thiện](../../experiments/random_baseline/plots/cartpole-v1_rewards.png)

![MountainCar-v0: đường điểm phẳng lì tại -200 (thua 100%)](../../experiments/random_baseline/plots/mountaincar-v0_rewards.png)

### Trả lời 4 câu hỏi Random Agent (Mục 3)

1. **Reward trung bình của Random Agent?** CartPole đạt **`23.76 ± 14.05`** (chưa tới 5% mức tối đa 500). MountainCar luôn nhận mức tệ nhất **`-200.00`**.
2. **Có xu hướng tăng theo thời gian không?** **Không.** Nửa sau (`22.31`) còn thấp hơn nhẹ nửa đầu (`25.22`); MountainCar đứng yên ở `-200` từ đầu tới cuối.
3. **Random Agent có hội tụ không?** **Không hội tụ về cách chơi tốt** vì không học hỏi gì sau mỗi ván — điểm trung bình chỉ ổn định quanh mức ăn may cố định.
4. **Vì sao cần một policy học được?** Vì bấm ngẫu nhiên bỏ qua hoàn toàn góc gậy và điểm thưởng. Một chiến lược học được sẽ biết nhìn tình huống thực tế để đẩy đúng hướng và giữ thăng bằng lâu dài.

---

## 4. MDP & Dynamic Programming cho CartPole-v1

> **Phân loại trên bản đồ RL:** **`Single-Agent RL`** · **`Model-Based` (Planning)** · **`Dynamic Programming` (VI / PI)** · **`Tabular` (Dạng bảng)** · **`Episodic`** *(hành động rời rạc)*.

![Infographic luồng Sample -> Model-Based MDP -> Dynamic Programming -> Play (CartPole-v1, NB = 10)](../infographic/DP_FLOW/mdp_dp_pipeline.png)

### 4.1. Rời rạc hóa trạng thái — Bins (State Discretization)

```text
Giới hạn 4 chiều (vị trí ±2.4 · tốc độ ±3 · góc ±12° · tốc độ góc ±3)
  → Chia đều thành NB khoảng (gán mỗi chiều 1 số thứ tự)
  → Gộp thành 1 mã ô duy nhất: 0 .. NB^4 - 1 + 1 ô thua (TERM)
  → Ví dụ 10 bins: 10,000 ô thường + 1 ô thua (|S| = 10,001)
```

- **Nếu tăng số bins thì điều gì xảy ra?** Khoảng giá trị của mỗi ô (*state range*) thu nhỏ lại giúp mô tả trạng thái chi tiết hơn, nhưng tổng số trạng thái $S = NB^4$ tăng vọt theo lũy thừa bậc 4 (**`256 → 10,000 → 38,416 → 104,976` ô**), kéo theo bộ nhớ lưu trữ, thời gian tính toán và nhu cầu dữ liệu mẫu tăng theo cấp số mũ.
- **Trade-off độ chính xác vs chi phí tính toán?** **Tỉ lệ thuận — đánh đổi trực tiếp theo số bins:** Muốn **tăng độ chính xác** thì tăng số bins để thu nhỏ *state range*, giúp mô hình phân biệt nhiều trạng thái hơn, nắm rõ các trạng thái liên hệ với nhau thế nào và chọn hành động chính xác hơn; nhưng đổi lại số trạng thái phình lớn ($NB^4$) làm **chi phí tính toán và lưu trữ tăng cao**. Ngược lại, ít bins giúp tính nhẹ nhưng ô quá rộng làm mất chi tiết. *(Kiểm chứng định lượng ở Mục 4.2–4.4.)*

### 4.2. Thu thập & Kiểm định Samples (Config & Result — 500,000 bước, seed = 42)

#### Config thu thập mẫu
- **Config:** [`configs/config_lab1_csr.yaml`](../../configs/config_lab1_csr.yaml) · **Code:** [`src/empirical_model.py`](../../src/empirical_model.py) & [`legacy/model_audit.py`](../../legacy/model_audit.py) (`sample_cartpole_transitions` → `StateDiscretizer` → `build_empirical_model_audit`) · **Run:** `python -m labs.lab1_rl_foundations.legacy.run_phase2_audit`
- **Nơi lưu Samples & MDP:** `experiments/phase2_model_audit/results/cartpole_500k.npz` (`500k` dòng `(s, a, r, s', terminated)`, ~`15.1 MB`, `.gitignore`; metadata ở [`cartpole_500k.meta.json`](../../experiments/phase2_model_audit/results/cartpole_500k.meta.json)) & `nb_<NB>/{counts_a0, counts_a1, n_sa}.npz`.

| Tham số | Giá trị | Ý nghĩa |
| :--- | :--- | :--- |
| `sampling` / `seed` | `uniform` / `42` | Lấy mẫu đều 4 chiều (hỗ trợ `--sampling rollout`) |
| `n_samples` | `500,000` bước | Tổng mẫu chuyển trạng thái dùng chung |
| 5 mốc kiểm thử Q1 | `10k, 50k, 100k, 250k, 500k` | Cắt tăng dần từ tập 500k mẫu để vẽ đường độ phủ |
| `bins` | `4, 6, 8, 10, 14, 18` | 6 độ mịn lưới đánh giá song song |
| `bounds` (4 chiều) | `x: ±2.4`, `v: ±3.0`, `θ: ±12°`, `ω: ±3.0` | Biên cắt trước khi chia bin |

#### Result kiểm định 6 mức Bins (`500k` mẫu)

| Số bins | Tổng số ô | TB mẫu / cặp | Độ phủ (Coverage) | Ô ít mẫu nhất | Điểm mô phỏng (10k ván) | Dừng do gặp ô trống |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `976.6` | `100.00%` | `879 mẫu` | `13.5 ± 9.4` | `0.0%` |
| `6` | `1,296` | `192.9` | `100.00%` | `146 mẫu` | `15.4 ± 9.8` | `0.0%` |
| `8` | `4,096` | `61.0` | `100.00%` | `33 mẫu` | `16.8 ± 10.2` | `0.0%` |
| **`10`** | **`10,000`** | **`25.0`** | **`100.00%`** | **`9 mẫu`** | **`17.5 ± 10.3`** | **`0.0%`** |
| `14` | `38,416` | `6.5` | `99.86%` | `0 mẫu` | `19.1 ± 10.9` | `1.2%` |
| `18` | `104,976` | `2.4` | `90.75%` | `0 mẫu` | `9.0 ± 6.8` | `81.8%` |

> *Note (`500k` samples, `10k` ván, max `500` bước): `unseen_stop` tính trên **cả ván** (rủi ro dồn qua nhiều bước, khác `1 - Coverage` của 1 bước) — `14 bins`: TB **`16.6` bước** (`3–59`); `18 bins`: TB **`7.7` bước** (`1–59`).*

![Q1: Khi mật độ vượt 5–25 mẫu/cặp, độ phủ tiến sát 100% đúng đường lý thuyết](../../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png)

![Q2: Mô phỏng tiến sát game thật (22.3 bước) ở 14 bins (19.1), rồi gãy mạnh ở 18 bins (9.0)](../../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png)

- **Cần bao nhiêu samples để ước lượng tốt?** Cần trung bình từ **5 mẫu/cặp** để phủ gần kín (`~99.3%`), và từ **25 mẫu/cặp** để phủ **100% không còn ô trống**. Với 500k mẫu chỉ lưới tối đa **`10 bins`** đạt mức này (lưới 18 bins cần tới **`~5.25 triệu mẫu`**).
- **Model ước lượng có chính xác không?** **Chỉ là bản xấp xỉ, không tuyệt đối.** Điểm thưởng ước lượng đúng 100% (vì luôn `+1`), còn luật chuyển trạng thái bị lệch do **gộp ô quá thô** ở lưới nhỏ (chết sớm hơn game thật `22.3` bước) và **thiếu dữ liệu** ở 18 bins (`81.8%` ván dừng vì gặp ô trống).

### 4.3. Mô hình hóa & Xây dựng Mô hình MDP (P 3D · R 2D · CSR)

Một MDP được định nghĩa bởi bộ 5 **$(S, A, P, R, \gamma)$**, với **mục tiêu** là tìm **policy tối ưu $\pi^*(a \mid s)$** *(dạng bảng tất định $\pi^*(s) \to a$)* cực đại hóa tổng phần thưởng kỳ vọng chiết khấu $\mathbb{E}\big[\sum_{k \ge 0} \gamma^k r_{t+k}\big]$:

- **$S$ (Trạng thái):** sau khi rời rạc hóa `10 bins` ở Mục 4.1 → `10,000` ô sống (`0..9999`) + `1` ô thua `TERM = 10,000` (`|S| = 10,001`).
- **$A$ (Hành động):** rời rạc `{0: Trái, 1: Phải}` (`|A| = 2`).
- **$P(s' \mid s, a)$ (Luật chuyển trạng thái):** ước lượng từ `500k` mẫu ở Mục 4.2 thành **khối 3D `|A| × 10,001²`** (`2` lát hình vuông `10,001 × 10,001`), lưu nén thưa **CSR** (`99.93%` bằng `0` → giảm từ `~800 MB` xuống **`< 1 MB`**, truy cập `P[a][s, s']`).
- **$R(s, a)$ (Phần thưởng):** bảng **2D `10,001 × |A|`** nhận `+1.0` mỗi bước sống (`0.0` tại hàng `TERM`).
- **$\gamma$ (Hệ số chiết khấu):** `0.99`.

$$\hat{P}(s' \mid s, a) = \frac{\text{Số lần đi } (s, a \to s')}{\text{Tổng số lần gặp } (s, a)}, \qquad \hat{R}(s, a) = 1.000 \text{ (mọi cặp đã gặp; } 0 \text{ tại TERM)}$$

![Infographic cấu trúc mô hình MDP (NB = 10): khối 3D P(s'|s,a) |A| x 10,001², bảng 2D R(s,a) 10,001 x |A|, và nén thưa CSR < 1 MB](../infographic/MDP_result/img.png)

- **Vì sao CartPole gốc không phải MDP hữu hạn?** Vì 4 thông số trạng thái `[x, v, θ, ω]` là **số thực liên tục** nên có vô số tình huống, không thể liệt kê thành bảng hữu hạn trước khi rời rạc hóa.
- **Vì sao không áp dụng trực tiếp DP trên môi trường gốc?** DP dạng bảng cần 2 điều kiện: **(1) tập trạng thái hữu hạn** (giải quyết bằng `bins` ở Mục 4.1) và **(2) biết trước bảng chuyển $P(s'\mid s,a)$** (ước lượng từ `500k` mẫu ở Mục 4.2 → đóng gói thành `MDP` CSR ở đây).

### 4.4. Dynamic Programming: Thuật toán (VI vs PI) & Đánh giá vs Random Agent

#### 4.4.1. Thuật toán Value Iteration vs Policy Iteration

- **Value Iteration (VI)** *(dừng khi $\max_s |V_{k+1}(s) - V_k(s)| < \varepsilon$)*:
  $$V_{k+1}(s) = \max_a \sum_{s'} \hat{P}(s' \mid s, a)\big[\hat{R}(s, a) + \gamma V_k(s')\big], \qquad \pi^*(s) = \arg\max_a \sum_{s'} \hat{P}(s' \mid s, a)\big[\hat{R}(s, a) + \gamma V^*(s')\big]$$
- **Policy Iteration (PI)** *(lặp **Policy Evaluation** + **Policy Improvement**, dừng khi $\pi' = \pi$)*:
  - **PE lặp (`PI-iter`):** $V_{k+1}(s) = \sum_{s'} \hat{P}(s' \mid s, \pi(s))\big[\hat{R}(s, \pi(s)) + \gamma V_k(s')\big]$
  - **PE giải thẳng (`PI-spsolve`):** $(I - \gamma P_\pi) V^\pi = R_\pi \;\Rightarrow\; V^\pi = (I - \gamma P_\pi)^{-1} R_\pi$
  - **Policy Improvement:** $\pi'(s) = \arg\max_a \sum_{s'} \hat{P}(s' \mid s, a)\big[\hat{R}(s, a) + \gamma V^\pi(s')\big]$

- **Kiểm chứng:** Bài toán mẫu 2 trạng thái khớp chuẩn ✓ · Lặp vs Giải trực tiếp sai lệch `< 0.00001` ✓ · Chiến lược VI & PI khớp `100%` (`10 bins`) và `99.97%` (`14 bins`) ✓ · Đo RAM thật trên 3 tiến trình độc lập.

![Infographic 3 bảng đầu ra của Dynamic Programming (NB = 10): V* (1D) -> R + γP·V -> Q* (2D) -> argmax -> π* (1D, O(1) PLAY) qua ô 5595](../infographic/DP_OUTPUT/img.png)

| Số bins | Phương pháp | Số vòng ngoài | Tổng lượt quét | Thời gian chạy (3 lần) | RAM đỉnh (tăng thêm) | Chi phí / vòng |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`10`** | **Value Iteration (VI)** | `969` | `969` | **`0.905 ± 0.051s`** | **`126.1 MB` (`+0.2 MB`)** | `0.93 ms` |
| `10` | **PI — Đánh giá lặp (PI-iter)** | **`8`** | `4,676` | `1.015 ± 0.036s` | `129.4 MB` (`+3.7 MB`) | `126.9 ms` |
| `10` | **PI — Giải trực tiếp (spsolve)** | **`8`** | `8 lần giải hệ` | `10.099 ± 0.365s` | **`227.3 MB` (`+101.6 MB`)** | **`1,262 ms`** |
| **`14`** | **Value Iteration (VI)** | `1,376` | `1,376` | **`4.240 ± 0.442s`** | **`132.9 MB` (`+6.2 MB`)** | `3.08 ms` |
| `14` | **PI — Đánh giá lặp (PI-iter)** | **`11`** | `9,774` | `6.310 ± 0.066s` | `140.4 MB` (`+13.1 MB`) | `573.6 ms` |
| `14` | **PI — Giải trực tiếp (spsolve)** | **`11`** | `11 lần giải hệ` | **`120.201 ± 11.126s`** | **`516.5 MB` (`+389.0 MB`)** | **`10,927 ms`** |

![Q1 (10 bins): VI cần 969 lượt quét, ít hơn nhiều so với PI lặp (4,676)](../../experiments/phase3_dp/plots/nb_10/convergence.png)

![Q2 (10 bins): giải trực tiếp chậm gấp 11.2× và tốn thêm 101.6 MB RAM](../../experiments/phase3_dp/plots/nb_10/resources.png)

![Q2 (14 bins): giải trực tiếp vọt lên 120.2 giây và tốn thêm 389 MB RAM](../../experiments/phase3_dp/plots/nb_14/resources.png)

- **Q1. Phương pháp nào hội tụ nhanh hơn?** **Theo số vòng đổi chiến lược:** PI ít hơn hẳn (chỉ `8` vòng so với `969` vòng của VI). **Theo thời gian chạy thật:** **VI nhanh nhất** (`0.905s` / `4.24s`), sát sau là PI lặp (`1.015s` / `6.31s`); còn PI giải trực tiếp chậm nhất (**chậm hơn VI `11×–28×`**).
- **Q2. Phương pháp nào tốn tài nguyên hơn?** **PI giải trực tiếp (`spsolve`) tốn tài nguyên nhất:** ngốn `227.3 MB` (`10 bins`) rồi vọt lên `516.5 MB` (`+389 MB`) và `10.9 giây/vòng` ở `14 bins` vì bảng trung gian khi giải hệ phương trình 4 chiều bị phình dày rất mạnh (LU fill-in). **VI nhẹ nhất.**

#### 4.4.2. Đánh giá & So sánh Policy DP vs Random Agent (CartPole-v1 thật, 100 ván)

| Tiêu chí | Kết quả nổi bật | Chi tiết |
| :--- | :---: | :--- |
| **1. Reward trung bình** | **`329.2 vs 22.3` (gấp `14.8×`)** | `10 bins` đạt `329.2 ± 114.1` (ván tệ nhất `157` vẫn cao hơn ván tốt nhất của Random là `113`; `17%` đạt tối đa `500`). `14 bins` đạt `325.3 ± 119.6` (`18%` đạt `500`). |
| **2. Tốc độ hội tụ** | **`0.905s` vs Không học** | Random không học nên không hội tụ. DP tìm ra chiến lược tối ưu chỉ sau `0.905 giây` (`969` lượt quét VI hoặc `8` vòng PI ở `10 bins`). |
| **3. Độ ổn định** | **`0/100` ván bị đổ gậy** | Ổn định hơn rõ rệt so với Random (độ dao động tương đối `34.7%` vs `53.6%`). Cả 100 ván đều giữ gậy đứng vững; các ván dừng sớm chỉ do xe trôi chạm biên ngang (vì dữ liệu lấy đều thay vì tập trung vào đường đi thật). |

![Biểu đồ hộp trên CartPole-v1 thật: chiến lược DP vượt xa Random Agent (~14.8×)](../../experiments/phase3_dp/plots/nb_10/eval_vs_random.png)

![Bản đồ giá trị & quyết định (góc gậy × tốc độ nghiêng): DP tự học quy tắc đẩy xe đón theo hướng gậy đổ](../../experiments/phase3_dp/plots/nb_10/heatmap_V_pi.png)

- **Video demo Inference trực tiếp (`NB = 10`, [demo_cartpole_dp_inference.py](../../legacy/demo/demo_cartpole_dp_inference.py)):**
  - **Random vs VI vs PI-iter vs PI-spsolve:** Demo: [`../experiments/phase3_dp/media/inference_3_algorithms.mp4`](../../experiments/phase3_dp/media/inference_3_algorithms.mp4) *(cả 3 phương pháp DP cho quỹ đạo y hệt nhau, giữ gậy đứng thẳng và vượt xa Random)*
  - **DP thắng chạm trần `500` bước (`truncated`):** Demo: [`../experiments/phase3_dp/media/win_at_500step.mp4`](../../experiments/phase3_dp/media/win_at_500step.mp4) *(chiến lược `NB = 10` giữ gậy đứng trọn vẹn `500/500` bước)*
  - **DP vượt mốc `500` bước (`--no-truncate`, `seed = 110`):** Demo: [`../experiments/phase3_dp/media/over_500step_no_truncate.mp4`](../../experiments/phase3_dp/media/over_500step_no_truncate.mp4) *(bỏ giới hạn `500` bước — sống tới `2,061` bước trước khi xe trôi vượt biên `|x| > 2.40`, gậy vẫn đứng)*

---

## 5. Phân tích bản chất thuật toán (5 câu trọng tâm)

1. **DP có cần mô hình môi trường không?**
   **Có — bắt buộc.** Muốn chọn hành động tốt nhất, DP phải biết trước xác suất rơi vào từng tình huống kế tiếp và phần thưởng tương ứng. Khi chạy DP ở Phase 3, thuật toán chỉ tính toán trên bảng mô hình đã ước lượng ở Phase 2 chứ không chơi thử trên môi trường thật.
2. **Vì sao phải ước lượng xác suất chuyển trạng thái trước khi chạy DP?**
   Vì môi trường thật như CartPole là hộp đen vật lý, không cung cấp sẵn bảng xác suất "bấm nút này sẽ sang ô nào". Không ước lượng trước thì DP không có đầu vào — và nếu ước lượng thiếu mẫu (như ở 14 bins), mô hình bị ảo tưởng (`22%` số ô tưởng sống mãi) khiến chiến lược bị lệch.
3. **Với 100,000 trạng thái (18 bins), DP còn khả thi không?**
   **Không còn khả thi thực tế.** Cách giải trực tiếp sẽ quá tải RAM và thời gian. Nhưng rào cản lớn hơn là **thiếu dữ liệu**: với 500k mẫu chia cho 105 nghìn ô, trung bình chỉ có `2.4` mẫu/cặp nên tới **`81.8%`** ván mô phỏng gãy do ô trống; muốn đủ dữ liệu phải thu tới **`~5.25 triệu mẫu`**.
4. **Vì sao DP khó áp dụng trực tiếp cho môi trường liên tục?**
   DP dạng bảng phải lưu điểm cho từng ô rời rạc, còn môi trường liên tục có vô số trạng thái. Khi ép chia ô đều, số lượng ô phình to theo cấp số mũ ("lời nguyền số chiều"): chia ít ô thì thô và mất chi tiết (làm xe trôi biên), chia nhiều ô thì thiếu dữ liệu nghiêm trọng.
5. **Ưu điểm và nhược điểm lớn nhất của Model-Based DP?**
   - **Ưu điểm lớn nhất:** Khi đã có mô hình đủ tốt, DP tìm ra chiến lược tối ưu rất nhanh, ổn định và không cần chơi thử thêm trên môi trường thật (chỉ `0.905 giây` đã nâng điểm lên `329.2`, gấp `14.8×` Random).
   - **Nhược điểm lớn nhất:** Phụ thuộc hoàn toàn vào chất lượng mô hình ước lượng (mô hình sai thì chiến lược sai theo) và nhanh chóng bế tắc khi bài toán liên tục hoặc có nhiều chiều trạng thái.
