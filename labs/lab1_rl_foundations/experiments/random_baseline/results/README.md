# Lab 1 · Phase 1 — Chỉ mục kết quả Random Baseline

- **Motivation/Background**: Lưu trữ tập trung số liệu thống kê, metadata môi trường và biểu đồ đường học của Random Agent trên `CartPole-v1` và `MountainCar-v0` để làm mốc chuẩn cho toàn Lab 1.
- **Purpose**: Lập chỉ mục 5W1H cho toàn bộ artifact kết quả của Phase 1 theo [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md).
- **Overview Pipeline**: Chạy [phase1_random_baseline.py](../../../legacy/phase1_random_baseline.py) (`--env both --episodes 200 --seed 42 --window 20`) → lưu JSON tổng hợp vào `results/` và hai biểu đồ PNG vào `plots/`.
- **Detailed Plan**: Giao thức 5W1H, bảng chỉ mục artifact và lệnh tái lập.
- **References**: [PHASE1_REPORT.md](../../../docs/phases/PHASE1_REPORT.md), [phase1_random_baseline.py](../../../legacy/phase1_random_baseline.py), [env_inspection.py](../../../legacy/env_inspection.py), [demo_cartpole_hud.py](../../../legacy/demo_cartpole_hud.py), [demo_mountaincar_hud.py](../../../legacy/demo_mountaincar_hud.py), [demo_cartpole_hud_config_terminate.py](../../../legacy/demo/demo_cartpole_hud_config_terminate.py), [demo_mountain_car_hud_config_terminate.py](../../../legacy/demo/demo_mountain_car_hud_config_terminate.py), [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-14T19:50:00+07:00
- **Last Updated**: 2026-12-21T13:28:00+07:00

`[STATUS: COMPLETED]`

---

## Giao thức 5W1H

> **5W1H — Phase 1 Uniform Random Baseline (`200` episodes, `seed=42`, `window=20`)**
> - **What**: Spec 2 môi trường, tổng reward mỗi episode (`mean`, `std`, `median`, `p10`, `min`, `max`), đối chiếu nửa đầu vs nửa sau (`100` ep đầu → `100` ep sau), tỉ lệ đạt mục tiêu và số episode `terminated` / `truncated` trên `CartPole-v1` và `MountainCar-v0`.
> - **Why**: Hoàn thành Mục 2 & Mục 3 của Lab 1 — lập baseline hành vi ngẫu nhiên và kiểm chứng không có xu hướng học tập/hội tụ.
> - **When**: Đo ngày `2026-12-15T23:13:05+07:00`, `200` episodes/môi trường, `seed = 42`.
> - **Where**: [phase1_summary.json](phase1_summary.json), [cartpole-v1_rewards.png](../plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../plots/mountaincar-v0_rewards.png); chạy trên CPU Windows (Python `3.13.14`, Gymnasium `1.4.0`, NumPy `2.5.1`, Matplotlib `3.11.0`).
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 1 và đánh giá học phần.
> - **How**: `env.action_space.seed(42)` và `env.reset(seed=42 + ep)` (`ep = 0..199`); `RandomAgent` chọn hành động đều độc lập với quan sát; biểu đồ vẽ reward từng episode, moving average `window = 20`, cumulative mean và đường overall mean.

## Chỉ mục hiện vật

| Hiện vật | Mô tả 5W1H (What / How / Why) |
| :--- | :--- |
| [phase1_summary.json](phase1_summary.json) | **What**: Metadata 2 môi trường và thống kê đầy đủ `200` episodes (`CartPole-v1`: `23.77 ± 14.05`, exact `23.765`; `MountainCar-v0`: `-200.00 ± 0.00`). **How**: Xuất tự động bởi [phase1_random_baseline.py](../../../legacy/phase1_random_baseline.py). **Why**: Nguồn số liệu chính cho [PHASE1_REPORT.md](../../../docs/phases/PHASE1_REPORT.md). |
| [cartpole-v1_rewards.png](../plots/cartpole-v1_rewards.png) | **What**: Biểu đồ learning curve `CartPole-v1` (episode reward, MA 20, cumulative mean, overall mean `23.77`). **How**: Vẽ bởi `plot_learning_curve` trong [phase1_random_baseline.py](../../../legacy/phase1_random_baseline.py). **Why**: Minh họa dao động ngẫu nhiên và không cải thiện theo thời gian. |
| [mountaincar-v0_rewards.png](../plots/mountaincar-v0_rewards.png) | **What**: Biểu đồ learning curve `MountainCar-v0` (phẳng tuyệt đối ở `-200.00` trên cả 200 episodes). **How**: Vẽ bởi `plot_learning_curve` trong [phase1_random_baseline.py](../../../legacy/phase1_random_baseline.py). **Why**: Chứng minh chính sách ngẫu nhiên không thể tích lũy động lượng vượt dốc. |
| [first_episode_trace.json](first_episode_trace.json) | **What**: Trace từng bước minh họa của 1 episode CartPole và MountainCar từ pipeline 3-seed. **How**: Ghi bởi [run_random.py](../../../legacy/run_random.py). **Why**: Tham khảo chi tiết vòng tương tác từng bước `(s, a, r, s', terminated, truncated)`. |
| [cartpole_hud_demo.png](../plots/cartpole_hud_demo.png) & [mountaincar_hud_demo.png](../plots/mountaincar_hud_demo.png) | **What**: Ảnh chụp giao diện Pygame HUD trực quan cho `CartPole-v1` (4 thông số state) và `MountainCar-v0` (2 thông số state). **How**: Sinh bằng [demo_cartpole_hud.py](../../../legacy/demo_cartpole_hud.py) và [demo_mountaincar_hud.py](../../../legacy/demo_mountaincar_hud.py). **Why**: Minh họa trực tiếp Mục 2 trong báo cáo Markdown, HTML và Notebook. |
| [cart_poly_no_truncate.mp4](../media/cart_poly_no_truncate.mp4) & [cart_poly_truncate.mp4](../media/cart_poly_truncate.mp4) | **What**: Video demo `CartPole-v1` minh họa 2 trường hợp kết thúc `terminated` (không truncate) và `truncated` (đạt 500 bước). **How**: Quay từ cửa sổ HUD `CartPole-v1`. **Why**: Giúp quan sát trực tiếp điều kiện kết thúc episode ở Mục 2. |
| [mountain_car_truncate.mp4](../media/mountain_car_truncate.mp4) | **What**: Video demo `MountainCar-v0` dùng chung cho cả `truncate` và `no truncate` *(riêng MountainCar: `no truncate = truncate` vì dễ nhìn)*. **How**: Quay từ cửa sổ HUD `MountainCar-v0`. **Why**: Minh họa trực quan động lực học leo dốc và giới hạn 200 bước. |
| [cartpole_config_terminate.mp4](../media/cartpole_config_terminate.mp4) & [mountain_car_config_terminate.mp4](../media/mountain_car_config_terminate.mp4) | **What**: Video demo HUD 3 chế độ cấu hình (`default` / `relaxed` / `no_truncate`) cho `CartPole-v1` và `MountainCar-v0`. **How**: Quay trực tiếp từ [demo_cartpole_hud_config_terminate.py](../../../legacy/demo/demo_cartpole_hud_config_terminate.py) và [demo_mountain_car_hud_config_terminate.py](../../../legacy/demo/demo_mountain_car_hud_config_terminate.py). **Why**: Cho phép đối chiếu trực tiếp điều kiện dừng mặc định, nới lỏng ngưỡng `terminated`/`truncated`, và tắt hẳn `TimeLimit` (`max_episode_steps=-1`). |

## Tái lập

```powershell
python -m labs.lab1_rl_foundations.legacy.phase1_random_baseline --env both --episodes 200 --seed 42 --window 20
```
