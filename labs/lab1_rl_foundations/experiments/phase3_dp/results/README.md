# Lab 1 · Phase 3 — Chỉ mục kết quả Dynamic Programming (`phase3_dp`)

- **Motivation/Background**: Áp dụng trực tiếp Dynamic Programming (Value Iteration, Policy Iteration lặp `PI-iter`, và Policy Iteration giải hệ tuyến tính trực tiếp `PI-spsolve`) lên hai ma trận chuyển trạng thái CSR đã kiểm định ở Phase 2 (`NB ∈ {10, 14}`, read-only) để so sánh tốc độ hội tụ (Q1), chi phí tài nguyên thật gồm Peak RSS C/SuperLU (Q2), và hiệu năng chơi trên `CartPole-v1` thật so với Random Agent (Mục 4.5).
- **Purpose**: Lập chỉ mục 5W1H cho toàn bộ hiện vật kết quả của Phase 3 CSR Dynamic Programming theo [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md).
- **Overview Pipeline**: Cổng kiểm chứng Step 0 Toy MDP 2-state → nạp read-only Phase 2 `nb_{10,14}` CSR → chạy `VI`, `PI-iter`, `PI-spsolve` qua `3` subprocess độc lập/phương pháp trong [run_phase3_dp.py](../../../legacy/run_phase3_dp.py) → đánh giá `100` episodes `CartPole-v1` thật vs `10,000` episodes Random → xuất JSON/CSV/PNG (tracked) và `dp_solution.npz` (gitignored).
- **Detailed Plan**: Giao thức 5W1H, chỉ mục hiện vật được track, hiện vật nhị phân gitignored và lệnh tái lập.
- **References**: [PHASE3_REPORT.md](../../../docs/phases/PHASE3_REPORT.md), [PHASE2_REPORT.md](../../../docs/phases/PHASE2_REPORT.md), [phase3_dp_core.py](../../../legacy/phase3_dp_core.py), [phase3_dp_plots.py](../../../legacy/phase3_dp_plots.py), [run_phase3_dp.py](../../../legacy/run_phase3_dp.py), [demo_cartpole_dp_inference.py](../../../legacy/demo/demo_cartpole_dp_inference.py), [.gitignore](../../../../../.gitignore), [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T10:50:00+07:00
- **Last Updated**: 2026-12-23T07:40:00+07:00

`[STATUS: COMPLETED]`

---

## Giao thức 5W1H

> **5W1H — Phase 3 Dynamic Programming trên mô hình CSR Phase 2 (`NB ∈ {10, 14}`, `γ = 0.99`, `ε = 1e-6`, `ε_eval = 1e-7`, `seed = 42`)**
> - **What**: Vòng ngoài, tổng sweep, wall-clock `mean ± std` (`3` runs/phương pháp), OS Peak RSS MB (`+Δ` vượt baseline, đo cả bộ nhớ native C/SuperLU), sai số chéo `max|V_iter - V_direct|`, tỷ lệ trùng chính sách `π_VI` vs `π_PI`, ví dụ `Q(5595, a)`, và kết quả chơi `100` episodes `CartPole-v1` thật (`mean ± std`, `min`, `median`, `% đạt 500`, mật độ `n(s,a)`).
> - **Why**: Trả lời định lượng Mục 4.4 (Q1: phương pháp nào hội tụ nhanh hơn; Q2: phương pháp nào tốn tài nguyên hơn), Mục 4.5 (DP vs Random trên env thật) và Mục 5 (bản chất model-based DP).
> - **When**: Đo lần đầu trên tập Phase 2 cố định (`seed = 42`, SHA-256 `ba5e0a7e...`) ngày `2026-12-15` và đóng gói đồng bộ vào repo học phần ngày `2026-12-21T10:50:00+07:00`.
> - **Where**: Kết quả JSON/CSV trong thư mục này (`results/`) và `10` biểu đồ PNG trong `../plots/nb_{10,14}/`; chạy trên CPU Windows (`Python 3.13.14`, `gymnasium==1.4.0`, `numpy==2.5.1`, `scipy==1.18.0`, `matplotlib==3.11.0`, `psutil==7.2.2`).
> - **Who**: Huy (nhóm Lab 1) — bổ sung báo cáo và thực nghiệm Phase 3 độc lập trên mô hình CSR Phase 2 song song với Study 3-seed.
> - **How**: Mỗi bộ giải (`VI`, `PI-iter`, `PI-spsolve`) chạy trong `3` subprocess Python tách biệt đo bằng `perf_counter()` và `psutil.Process().memory_info().peak_wset`; đánh giá thật clip observation vào `CARTPOLE_AUDIT_BOUNDS` trước khi mã hóa bằng [StateDiscretizer](../../../legacy/model_audit.py).

## Chỉ mục hiện vật (Tracked trên Git)

| Hiện vật | Mô tả 5W1H (What / How / Why) |
| :--- | :--- |
| [toy_mdp_summary.json](toy_mdp_summary.json) | **What**: Kết quả kiểm chứng Step 0 Toy MDP 2-state (`V* = (4.1727, 2.8777)`, `π* = (0, 1)`) kèm bảng trace từng sweep VI và từng vòng PI. **How**: Xuất bởi `run_toy_gate` trong [run_phase3_dp.py](../../../legacy/run_phase3_dp.py). **Why**: Cổng kiểm tra đúng đắn trước khi giải mô hình thật và làm ví dụ trực quan trong [PHASE3_REPORT.md](../../../docs/phases/PHASE3_REPORT.md). |
| [summary.json](summary.json) | **What**: Tổng hợp siêu dữ liệu môi trường chạy, kết quả Toy MDP và toàn bộ số liệu `NB = 10` & `NB = 14`. **How**: Xuất tự động cuối pipeline [run_phase3_dp.py](../../../legacy/run_phase3_dp.py). **Why**: Bản ghi tái lập tổng thể cho toàn bộ Phase 3. |
| [nb_10/metrics.json](nb_10/metrics.json) & [nb_14/metrics.json](nb_14/metrics.json) | **What**: Số đo đầy đủ theo từng `NB` (benchmarks 3 subprocess, `cross_check`, `real_eval`, `state_5595_example`, `completion_checks`). **How**: Ghi bởi `run_nb_experiment`. **Why**: Nguồn số liệu chính cho mọi bảng trong [PHASE3_REPORT.md](../../../docs/phases/PHASE3_REPORT.md). |
| [nb_10/convergence.csv](nb_10/convergence.csv) & [nb_14/convergence.csv](nb_14/convergence.csv) | **What**: Lịch sử từng sweep (`method`, `outer_iter`, `inner_sweep`, `total_sweep`, `delta`, `v_max`, `v_mean`, `elapsed_sec`). **How**: Ghi bởi `_write_convergence_csv`. **Why**: Đầu vào tái vẽ biểu đồ hội tụ Q1. |
| [nb_10/eval_vs_random.csv](nb_10/eval_vs_random.csv) & [nb_14/eval_vs_random.csv](nb_14/eval_vs_random.csv) | **What**: Return từng episode của `π_VI` (`100` ep) và `Random` (`10,000` ep) trên `CartPole-v1` thật (`seed = 42`). **How**: Ghi bởi `_write_eval_csv`. **Why**: Đầu vào tái vẽ boxplot Mục 4.5 và kiểm định độ ổn định. |
| `nb_{10,14}/convergence.png` ([NB=10](../plots/nb_10/convergence.png), [NB=14](../plots/nb_14/convergence.png)) | **What**: Đồ thị `max|ΔV|` (log) theo tổng sweep tích lũy của `VI`, `PI-iter`, `PI-spsolve`. **How**: Vẽ bởi `plot_dp_convergence`. **Why**: Trả lời trực quan Q1 (tốc độ hội tụ). |
| `nb_{10,14}/resources.png` ([NB=10](../plots/nb_10/resources.png), [NB=14](../plots/nb_14/resources.png)) | **What**: Bar chart thời gian `mean ± std` và Peak RSS RAM (MB). **How**: Vẽ bởi `plot_dp_resources`. **Why**: Trả lời trực quan Q2 (bùng nổ LU fill-in của `PI-spsolve`). |
| `nb_{10,14}/eval_vs_random.png` ([NB=10](../plots/nb_10/eval_vs_random.png), [NB=14](../plots/nb_14/eval_vs_random.png)) | **What**: Boxplot phân phối độ dài episode `π_DP` vs Random Agent trên `CartPole-v1` thật. **How**: Vẽ bởi `plot_eval_vs_random`. **Why**: Minh họa Mục 4.5 (DP gấp `14.8×` Random). |
| `nb_{10,14}/heatmap_V_pi.png` ([NB=10](../plots/nb_10/heatmap_V_pi.png), [NB=14](../plots/nb_14/heatmap_V_pi.png)) | **What**: Lát cắt 2D `θ × θ̇` của `V*(s)` và ranh giới quyết định `π*(s)` tại `x_bin = v_bin = NB//2`. **How**: Vẽ bởi `plot_value_policy_heatmap`. **Why**: Kiểm chứng trực giác vật lý và hiện tượng bão hòa ảo `V ≈ 100` ở `NB = 14`. |
| `nb_{10,14}/visited_nsa_hist.png` ([NB=10](../plots/nb_10/visited_nsa_hist.png), [NB=14](../plots/nb_14/visited_nsa_hist.png)) | **What**: Histogram mật độ mẫu Phase 2 `n(s, a)` tại các bước mà `π_DP` đi qua trên môi trường thật. **How**: Vẽ bởi `plot_visited_nsa_histogram`. **Why**: Giải thích nguyên nhân trôi biên `|x| ≥ 2.4` bằng bằng chứng dữ liệu. |
| [inference_3_algorithms.mp4](../media/inference_3_algorithms.mp4) | **What**: Video HUD quay trực tiếp Inference trên `CartPole-v1` (`NB = 10`, cùng seed) so sánh `Random` vs `VI` vs `PI-iter` vs `PI-spsolve`. **How**: Quay từ [demo_cartpole_dp_inference.py](../../../legacy/demo/demo_cartpole_dp_inference.py). **Why**: Minh họa trực quan Mục 4.5 (3 bản DP giữ gậy đứng thẳng và đi quỹ đạo y hệt nhau). |
| [win_at_500step.mp4](../media/win_at_500step.mp4) | **What**: Video HUD quay trực tiếp chính sách DP (`NB = 10`) giữ gậy đứng trọn vẹn `500/500` bước (`truncated`). **How**: Quay từ [demo_cartpole_dp_inference.py](../../../legacy/demo/demo_cartpole_dp_inference.py). **Why**: Minh họa trường hợp thắng chạm trần chuẩn `CartPole-v1` (`500` bước) ở Mục 4.5. |
| [over_500step_no_truncate.mp4](../media/over_500step_no_truncate.mp4) | **What**: Video HUD quay trực tiếp chính sách DP (`NB = 10`, `VI`, `seed = 110`, `--no-truncate`) chạy vượt mốc `500` bước và đạt `2,061` bước liên tục trước khi xe trôi vượt biên `|x| > 2.40` (gậy vẫn đứng). **How**: Quay từ [demo_cartpole_dp_inference.py](../../../legacy/demo/demo_cartpole_dp_inference.py) với `--no-truncate`. **Why**: Chứng minh năng lực giữ thăng bằng dài hạn vượt xa giới hạn `TimeLimit=500` của chiến lược DP học từ mô hình CSR. |

## Hiện vật nhị phân được Gitignore (tái sinh cục bộ)

Theo `.gitignore` (`/labs/*/experiments/*/results/**/*.npz`) và [LOGGING_CHECKPOINT_RULES.md](../../../../../agents/rules/LOGGING_CHECKPOINT_RULES.md), mảng giá trị & chính sách được nén vào tệp `.npz` và không commit lên Git:

- `nb_10/dp_solution.npz` & `nb_14/dp_solution.npz` (chứa `V_vi`, `pi_vi`, `V_pi`, `pi_pi`, `V_pi_iter`, `pi_pi_iter`, `V_pi_spsolve`, `pi_pi_spsolve`)

## Tái lập

```powershell
# Chạy đầy đủ Phase 3 (đọc read-only Phase 2 nb_10 & nb_14)
python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins 10 14 --runs 3 --gamma 0.99 --eps 1e-6 --eps-eval 1e-7 --eval-episodes 100 --random-episodes 10000 --seed 42 --worker-timeout 180
```
