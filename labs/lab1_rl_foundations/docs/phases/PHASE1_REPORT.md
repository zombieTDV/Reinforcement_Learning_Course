# Lab 1 · Phase 1 · Environment Inspection & Random Agent Baseline

- **Motivation/Background**: Trước khi xây dựng mô hình MDP và áp dụng thuật toán học tăng cường, cần khảo sát đầy đủ không gian trạng thái, hành động, phần thưởng, điều kiện kết thúc của `CartPole-v1` và `MountainCar-v0`, đồng thời đo một mốc chuẩn Random Agent có khả năng tái lập.
- **Purpose**: Trình bày đầy đủ kết quả Mục 1–3 của đề Lab 1 (cài đặt thư viện, khảo sát hai môi trường, thực nghiệm Random Agent 200 episodes/môi trường với `seed=42`, `window=20` và trả lời toàn bộ câu hỏi phân tích).
- **Overview Pipeline**: Cài đặt `gymnasium` / `numpy` / `matplotlib` → khảo sát metadata môi trường qua [env_inspection.py](../../legacy/env_inspection.py) → chạy Random Agent 200 episodes qua [phase1_random_baseline.py](../../legacy/phase1_random_baseline.py) → xuất JSON tổng hợp và hai biểu đồ đường học.
- **Detailed Plan**: §1 Chuẩn bị thư viện & cấu hình thực nghiệm; §2 Khảo sát môi trường (Mục 2 & trả lời 5 câu hỏi); §3 Random Agent 200 episodes (Mục 3, khối 5W1H, biểu đồ & trả lời 4 câu hỏi); §4 Kiểm tra hoàn thành Phase 1 & lệnh tái lập.
- **References**: [Lab1.pdf](../../../../docs/assignments/Lab1.pdf), [REQUIREMENT.md](../REQUIREMENT.md), [phase1_random_baseline.py](../../legacy/phase1_random_baseline.py), [env_inspection.py](../../legacy/env_inspection.py), [demo_cartpole_hud.py](../../legacy/demo_cartpole_hud.py), [demo_mountaincar_hud.py](../../legacy/demo_mountaincar_hud.py), [demo_cartpole_hud_config_terminate.py](../../legacy/demo/demo_cartpole_hud_config_terminate.py), [demo_mountain_car_hud_config_terminate.py](../../legacy/demo/demo_mountain_car_hud_config_terminate.py), [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json), [RESULTS_REPORTING.md](../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-11T15:39:00+07:00
- **Last Updated**: 2026-12-21T13:28:00+07:00

`[STATUS: COMPLETED]`

---

## Table of Contents

- [1. Mục 1 · Chuẩn bị thư viện & Cấu hình thực nghiệm](#1-mục-1--chuẩn-bị-thư-viện--cấu-hình-thực-nghiệm)
- [2. Mục 2 · Khảo sát môi trường](#2-mục-2--khảo-sát-môi-trường)
- [3. Mục 3 · Random Agent & Phân tích kết quả](#3-mục-3--random-agent--phân-tích-kết-quả)
- [4. Tiêu chí nghiệm thu Phase 1 & Tái lập](#4-tiêu-chí-nghiệm-thu-phase-1--tái-lập)

---

## 1. Mục 1 · Chuẩn bị thư viện & Cấu hình thực nghiệm

Thực nghiệm Phase 1 được chạy trên CPU Windows với môi trường Python và các thư viện đã kiểm chứng trực tiếp trong [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json):

| Thành phần | Giá trị thực đo | Vai trò |
| :--- | :--- | :--- |
| Python | `3.13.14` | Runtime thực thi CLI và unit test |
| `gymnasium` | `1.4.0` | Mô phỏng `CartPole-v1` và `MountainCar-v0` |
| `numpy` | `2.5.1` | Tính toán thống kê reward và moving average |
| `matplotlib` | `3.11.0` | Vẽ biểu đồ headless (`Agg`) lưu PNG |
| Giao thức seed | `seed = 42`, `episodes = 200`, `window = 20` | `env.action_space.seed(42)` và `env.reset(seed=42 + ep)` cho `ep = 0..199` |

Lệnh chạy từ gốc repository:

```powershell
python -m labs.lab1_rl_foundations.legacy.phase1_random_baseline --env both --episodes 200 --seed 42 --window 20
```

> **Ghi chú phạm vi:** Báo cáo Phase 1 sử dụng giao thức chuẩn 200 episodes (`seed=42`, `window=20`) trong [phase1_random_baseline.py](../../legacy/phase1_random_baseline.py). Đối với bảng đối chiếu ghép cặp 3 seeds giữa Random và Dynamic Programming ở Phase 3, xem thêm [ANALYSIS_ANSWERS.md](../reports/ANALYSIS_ANSWERS.md) và [AUDIT_LAB1_PHASE1_PHASE2.md](../../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md).

---

## 2. Mục 2 · Khảo sát môi trường

Metadata của hai môi trường được trích xuất trực tiếp từ Gymnasium bằng [env_inspection.py](../../legacy/env_inspection.py) và lưu trong [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json):

| Thuộc tính | `CartPole-v1` | `MountainCar-v0` |
| :--- | :--- | :--- |
| `observation_space` | `Box([-4.8, -inf, -0.41887903, -inf], [4.8, inf, 0.41887903, inf], (4,), float32)` | `Box([-1.2, -0.07], [0.6, 0.07], (2,), float32)` |
| Số chiều & loại state | **4 chiều liên tục**: vị trí xe $x$, vận tốc xe $\dot{x}$, góc cột $\theta$, vận tốc góc $\dot{\theta}$ | **2 chiều liên tục**: vị trí xe $x$, vận tốc xe $\dot{x}$ |
| `action_space` | `Discrete(2)` — `0`: đẩy trái, `1`: đẩy phải | `Discrete(3)` — `0`: tăng tốc trái, `1`: thả trôi, `2`: tăng tốc phải |
| Reward mỗi bước | `+1.0` cho mỗi bước (kể cả bước dẫn tới `terminated`) | `-1.0` cho mỗi bước (kể cả bước chạm cờ đích) |
| Điều kiện `terminated` | $\|x\| > 2.4$ m hoặc $\|\theta\| > 12^\circ$ ($\approx 0.20944$ rad) | $x \ge 0.5$ và $\dot{x} \ge 0$ (đạt đỉnh đồi phải) |
| Điều kiện `truncated` | Đạt giới hạn thời gian `500` bước (`TimeLimit`) | Đạt giới hạn thời gian `200` bước (`TimeLimit`) |
| Mục tiêu thành công | Giữ cột thăng bằng tối đa `500` bước (return = `500`) | Leo tới cờ đích `x >= 0.5` trong ít hơn `200` bước (return > `-200`) |

### Trực quan demo HUD & Video minh họa

Hai script chạy trực quan kèm HUD hiển thị trạng thái, hành động, reward theo thời gian thực (`30 FPS`): [demo_cartpole_hud.py](../../legacy/demo_cartpole_hud.py) và [demo_mountaincar_hud.py](../../legacy/demo_mountaincar_hud.py); cùng hai bản mở rộng cấu hình trực tiếp 3 chế độ (`default` / `relaxed` / `no_truncate`) và `N_EPISODES`: [demo_cartpole_hud_config_terminate.py](../../legacy/demo/demo_cartpole_hud_config_terminate.py) và [demo_mountain_car_hud_config_terminate.py](../../legacy/demo/demo_mountain_car_hud_config_terminate.py).

![CartPole-v1 Live State HUD Demo](../../experiments/random_baseline/plots/cartpole_hud_demo.png)

![MountainCar-v0 Live State HUD Demo](../../experiments/random_baseline/plots/mountaincar_hud_demo.png)

- **CartPole-v1 (terminated / không truncate):** Demo: [`../experiments/random_baseline/media/cart_poly_no_truncate.mp4`](../../experiments/random_baseline/media/cart_poly_no_truncate.mp4)
- **CartPole-v1 (truncate tại 500 bước):** Demo: [`../experiments/random_baseline/media/cart_poly_truncate.mp4`](../../experiments/random_baseline/media/cart_poly_truncate.mp4)
- **CartPole-v1 (HUD cấu hình 3 chế độ `default` / `relaxed` / `no_truncate`):** Demo: [`../experiments/random_baseline/media/cartpole_config_terminate.mp4`](../../experiments/random_baseline/media/cartpole_config_terminate.mp4)
- **MountainCar-v0 (truncate & no truncate):** Demo: [`../experiments/random_baseline/media/mountain_car_truncate.mp4`](../../experiments/random_baseline/media/mountain_car_truncate.mp4) *(riêng MountainCar: `no truncate = truncate` vì dễ nhìn)*
- **MountainCar-v0 (HUD cấu hình 3 chế độ `default` / `relaxed` / `no_truncate`):** Demo: [`../experiments/random_baseline/media/mountain_car_config_terminate.mp4`](../../experiments/random_baseline/media/mountain_car_config_terminate.mp4)

### Trả lời 5 câu hỏi khảo sát môi trường (Mục 2)

1. **State có bao nhiêu chiều?**
   `CartPole-v1` có **4 chiều** ($x, \dot{x}, \theta, \dot{\theta}$); `MountainCar-v0` có **2 chiều** ($x, \dot{x}$).
2. **State là liên tục (continuous) hay rời rạc (discrete)?**
   Cả hai môi trường đều có **state liên tục** (`gymnasium.spaces.Box`, kiểu `float32`). Riêng trong `CartPole-v1`, biên `observation_space` mặc định cho $x$ là `±4.8` và $\theta$ là `±0.41888 rad` (`±24°`, rộng gấp đôi ngưỡng dừng `±2.4` / `±12°`), còn hai vận tốc không bị chặn (`±inf`).
3. **Action là liên tục hay rời rạc?**
   Cả hai môi trường đều có **action rời rạc** (`Discrete(2)` cho `CartPole-v1`, `Discrete(3)` cho `MountainCar-v0`).
4. **Reward được tính như thế nào?**
   - `CartPole-v1`: thưởng dày đặc (*dense positive reward*), nhận `+1` ở mọi bước sống sót (bao gồm cả bước cuối khi vượt ngưỡng thất bại), nên tổng reward bằng đúng độ dài episode.
   - `MountainCar-v0`: phạt thời gian (*time-penalty / sparse-goal reward*), nhận `-1` ở mọi bước cho đến khi đạt đích `x >= 0.5` hoặc hết `200` bước — không có tín hiệu hướng dẫn trung gian nếu xe chưa chạm đỉnh.
5. **Khi nào episode kết thúc?**
   Mỗi bước `env.step(action)` trả về hai cờ độc lập theo chuẩn Gymnasium:
   - `terminated=True`: kết thúc do vật lý/mục tiêu (`|x| > 2.4` hoặc `|θ| > 12°` ở CartPole; `x >= 0.5` và `v >= 0` ở MountainCar).
   - `truncated=True`: kết thúc do hết ngân sách bước (`500` bước ở CartPole; `200` bước ở MountainCar).

---

## 3. Mục 3 · Random Agent & Phân tích kết quả

> **5W1H — Phase 1 Uniform Random Agent Baseline (`200` episodes/môi trường, `seed=42`)**
> - **What**: Tổng reward mỗi episode (`mean_reward`, `std_reward`, `median`, `min`, `max`), đối chiếu nửa đầu (`1..100`) vs nửa sau (`101..200`), tỉ lệ đạt mục tiêu và phân rã `terminated` / `truncated`.
> - **Why**: Thiết lập mốc chuẩn hành vi hoàn toàn ngẫu nhiên trên cả hai môi trường và kiểm chứng câu hỏi liệu Random Agent có học hoặc hội tụ theo thời gian hay không.
> - **When**: Đo ngày `2026-12-15T23:13:05+07:00`, chạy `200` episodes mỗi môi trường với `seed = 42` (`reset_seed = 42..241`, `action_space.seed(42)`).
> - **Where**: Số liệu chuẩn tại [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json), chỉ mục kết quả tại [results/README.md](../../experiments/random_baseline/results/README.md), biểu đồ tại [cartpole-v1_rewards.png](../../experiments/random_baseline/plots/cartpole-v1_rewards.png) và [mountaincar-v0_rewards.png](../../experiments/random_baseline/plots/mountaincar-v0_rewards.png); chạy trên CPU Windows.
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 1 và đối chiếu đánh giá học phần.
> - **How**: `RandomAgent.select_action(obs)` gọi `env.action_space.sample()` độc lập với `obs`, không cập nhật tham số hay bảng giá trị; vẽ đường reward từng episode, moving average `window = 20`, cumulative mean và đường overall mean.

### Bảng tổng hợp kết quả Random Agent (`200` episodes, `seed=42`)

| Môi trường | Episodes | Mean ± Std | Median / P10 | Min / Max | Nửa đầu (ep 1–100) | Nửa sau (ep 101–200) | `terminated` / `truncated` | Đạt mục tiêu |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CartPole-v1` | 200 | **23.77 ± 14.05** *(chính xác `23.765`)* | 20.0 / 11.0 | 9 / 91 | 25.22 | 22.31 | 200 / 0 | 0 / 200 (0.0%) |
| `MountainCar-v0` | 200 | **-200.00 ± 0.00** | -200.0 / -200.0 | -200 / -200 | -200.00 | -200.00 | 0 / 200 | 0 / 200 (0.0%) |

### Định nghĩa 5W1H cho từng chỉ số

| Chỉ số | Giải thích 5W1H (What / How / Why) |
| :--- | :--- |
| `Mean ± Std` | **What**: Trung bình và độ lệch chuẩn tổng reward trên `200` episodes. **How**: `np.mean` / `np.std` (ddof=0) trên mảng return 200 phần tử. **Why**: Đo hiệu năng kỳ vọng và độ biến thiên của chính sách ngẫu nhiên. |
| `Nửa đầu` vs `Nửa sau` | **What**: Trung bình return 100 episodes đầu so với 100 episodes sau. **How**: Tách mảng tại `half = 100`. **Why**: Kiểm định trực tiếp giả thuyết "reward có tăng theo thời gian không?". |
| `Moving Average (20)` | **What**: Trung bình trượt 20 episodes liên tiếp. **How**: Tích chập `np.convolve` với kernel đều dài `20`. **Why**: Làm mượt nhiễu từng episode để quan sát xu hướng dài hạn. |
| `Đạt mục tiêu` | **What**: Số episode đạt `500` bước (CartPole) hoặc `terminated=True` tại `x >= 0.5` (MountainCar). **How**: Đếm trên `200` episodes. **Why**: Cho biết xác suất giải bài toán bằng hành động ngẫu nhiên. |

### Biểu đồ đường học (Learning Curves)

![CartPole-v1 Random Agent Learning Curve](../../experiments/random_baseline/plots/cartpole-v1_rewards.png)

![MountainCar-v0 Random Agent Learning Curve](../../experiments/random_baseline/plots/mountaincar-v0_rewards.png)

### Trả lời 4 câu hỏi phân tích (Mục 3)

1. **Reward trung bình là bao nhiêu?**
   - `CartPole-v1`: **`23.77 ± 14.05`** (giá trị chính xác `23.765`, median `20.0`, dao động `9..91`), `0/200` episode đạt `500` bước — toàn bộ `200/200` episode đều kết thúc sớm do `terminated` (ngã cột hoặc lệch xe).
   - `MountainCar-v0`: **`-200.00 ± 0.00`** trên mọi episode (`min = max = -200`), `0/200` episode chạm cờ đích — toàn bộ `200/200` episode đều bị cắt `truncated` ở giới hạn `200` bước.
2. **Reward có tăng theo thời gian không?**
   **Không.** Trên `CartPole-v1`, trung bình nửa sau (`22.31`) thậm chí thấp hơn nhẹ nửa đầu (`25.22`), phản ánh dao động thống kê ngẫu nhiên quanh kỳ vọng ~22–24 bước; đường moving average 20 episodes chỉ dao động lên xuống quanh đường ngang `23.77`. Trên `MountainCar-v0`, đường return phẳng tuyệt đối ở `-200.00`.
3. **Agent có hội tụ (converge) không?**
   **Không có sự hội tụ học tập.** Chính sách ngẫu nhiên $\pi_{\text{rand}}(a\mid s) = \frac{1}{|A|}$ là cố định ngay từ đầu, không có hàm mục tiêu, không cập nhật tham số hay bảng giá trị theo reward. Đường cumulative mean tiến dần về hằng số (`23.77` ở CartPole, `-200.00` ở MountainCar) thuần túy do Luật số lớn (*Law of Large Numbers*), không phải do agent học được chính sách tốt hơn.
4. **Tại sao cần một policy học được (learned policy)?**
   - Trong `CartPole-v1`, để giữ cột thăng bằng cần hành động phụ thuộc trực tiếp vào trạng thái $(x, \dot{x}, \theta, \dot{\theta})$ (đẩy về phía cột đang nghiêng và bù vận tốc góc kịp thời). Chọn trái/phải 50–50 không thể triệt tiêu sai lệch góc tăng theo hàm mũ.
   - Trong `MountainCar-v0`, động cơ không đủ mạnh để leo thẳng lên đỉnh đồi phải; agent bắt buộc phải học một chuỗi hành động có phối hợp dài hạn (lùi lấy đà sang trái, đổi chiều đúng pha để tích lũy động năng vượt dốc). Chính sách ngẫu nhiên bị triệt tiêu động lượng qua lại quanh đáy thung lũng nên xác suất chạm đích gần như bằng `0`.

---

## 4. Tiêu chí nghiệm thu Phase 1 & Tái lập

| Tiêu chí | Trạng thái | Bằng chứng xác minh |
| :--- | :---: | :--- |
| Cài đặt & ghi nhận đúng phiên bản thư viện | **PASS** | `gymnasium==1.4.0`, `numpy==2.5.1`, `matplotlib==3.11.0` trong [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json) |
| Khảo sát đủ 2 môi trường & trả lời 5 câu hỏi Mục 2 | **PASS** | §2 phía trên, sinh tự động từ [env_inspection.py](../../legacy/env_inspection.py) |
| Chạy Random Agent ≥ 100 episodes (thực tế `200` ep, `seed=42`) | **PASS** | [phase1_random_baseline.py](../../legacy/phase1_random_baseline.py) & [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json) |
| Vẽ & lưu biểu đồ learning curve cho cả 2 môi trường | **PASS** | [cartpole-v1_rewards.png](../../experiments/random_baseline/plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../../experiments/random_baseline/plots/mountaincar-v0_rewards.png) |
| Kiểm chứng tự động bằng unit test | **PASS** | `test_phase1_random_baseline_smoke_and_summary` & `test_phase1_and_phase2_published_artifacts_integrity` trong [test_phase2_audit.py](../../tests/test_phase2_audit.py) |

**Tái lập nhanh:**

```powershell
python -m labs.lab1_rl_foundations.legacy.phase1_random_baseline --env both --episodes 200 --seed 42 --window 20
python -m pytest labs/lab1_rl_foundations/tests/test_phase2_audit.py -k phase1 -v
```
