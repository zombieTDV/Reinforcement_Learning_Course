# Lab 1 · Phase 2 — Chỉ mục kết quả Model-Based MDP Audit

- **Motivation/Background**: Lưu trữ tập trung toàn bộ số liệu tổng hợp, lưới độ phủ, metadata toàn vẹn SHA-256 và hai biểu đồ kiểm định của Phase 2 (Mục 4.1–4.3, không chạy DP/VI) để mọi bảng số liệu trong báo cáo đều truy xuất trực tiếp tới artifact trên Git.
- **Purpose**: Lập chỉ mục 5W1H cho các artifact kết quả của Phase 2 theo [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md).
- **Overview Pipeline**: Chạy [run_phase2_audit.py](../../../legacy/run_phase2_audit.py) (`--sampling uniform --seed 42`) → sinh `500,000` transitions thô (gitignored `.npz` + tracked `.meta.json`/`.sha256`) → ước lượng CSR $\hat{P}, \hat{R}$ cho 6 mức `NB` × 5 mức `N` → xuất CSV, JSON và 2 biểu đồ PNG.
- **Detailed Plan**: Giao thức 5W1H, bảng chỉ mục hiện vật được track và gitignored, lệnh tái lập.
- **References**: [PHASE2_REPORT.md](../../../docs/phases/PHASE2_REPORT.md), [model_audit.py](../../../legacy/model_audit.py), [audit_plots.py](../../../legacy/audit_plots.py), [run_phase2_audit.py](../../../legacy/run_phase2_audit.py), [.gitignore](../../../../../.gitignore), [RESULTS_REPORTING.md](../../../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-15T23:20:00+07:00
- **Last Updated**: 2026-12-15T23:20:00+07:00

`[STATUS: COMPLETED]`

---

## Giao thức 5W1H

> **5W1H — Phase 2 Model-Based MDP Estimation & Validation (`N = 500,000`, `seed = 42`, `NO DP/VI`)**
> - **What**: Độ phủ $(s, a)$ thực đo và lý thuyết Poisson $1 - e^{-\lambda}$, `n_min`, `SE_mean`, `SE_worst`, `nnz`, $\hat{R}$, và so sánh phân phối độ dài `10,000` episodes Random thuần trong $\hat{P}$ với `10,000` episodes thật (`CartPole-v1`: `22.26 ± 11.92`).
> - **Why**: Kiểm định định lượng Mục 4.2 (ảnh hưởng của số bins `NB ∈ {4, 6, 8, 10, 14, 18}`) và Mục 4.3 (Q1: cần bao nhiêu samples; Q2: mô hình ước lượng có chính xác không) mà không pha trộn DP/VI.
> - **When**: Đo ngày `2026-12-15T23:13:27+07:00`, `seed = 42`, tập `cartpole_500k.npz` (SHA-256 `ba5e0a7e...`).
> - **Where**: Các tệp CSV/JSON trong thư mục này và 2 biểu đồ trong `../plots/`; chạy trên CPU Windows (Python `3.13.14`, Gymnasium `1.4.0`, NumPy `2.5.1`, SciPy `1.18.0`, Matplotlib `3.11.0`).
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 2 và đánh giá học phần.
> - **How**: `generate_raw_cartpole_dataset` lấy `500,000` mẫu đều trên `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]`; `build_empirical_model_audit` ước lượng CSR $\hat{P}, \hat{R}$ trên 30 tổ hợp `(NB, N)`; `simulate_random_episodes_in_model` chạy 10k episodes thuần trong $\hat{P}$ và đo KS / Wasserstein-1.

## Chỉ mục hiện vật (Tracked trên Git)

| Hiện vật | Mô tả 5W1H (What / How / Why) |
| :--- | :--- |
| [summary.csv](summary.csv) | **What**: 6 dòng kết quả tổng hợp (`NB ∈ {4, 6, 8, 10, 14, 18}`) tại `N = 500,000` gồm cả Q1 (Coverage, SE) và Q2 (Model vs Real, KS, Wasserstein-1, `unseen_stop_pct`). **How**: Xuất tự động bởi [run_phase2_audit.py](../../../legacy/run_phase2_audit.py). **Why**: Nguồn trực tiếp cho bảng 5W1H trong [PHASE2_REPORT.md](../../../docs/phases/PHASE2_REPORT.md). |
| [coverage_grid.csv](coverage_grid.csv) | **What**: 30 dòng lưới đầy đủ `6 NB × 5 N` (`10k, 50k, 100k, 250k, 500k`). **How**: Cắt tiền tố từ cùng tập 500k mẫu. **Why**: Đầu vào kiểm chứng đường cong hội tụ Poisson $1 - e^{-\lambda}$ cho Q1. |
| [cartpole_500k.meta.json](cartpole_500k.meta.json) & [cartpole_500k.sha256](cartpole_500k.sha256) | **What**: Metadata lấy mẫu, thống kê kiểm định (`r == 1.0`, `0%` out-of-bounds, `7.72%` terminated) và checksum SHA-256 của tập dữ liệu nhị phân. **How**: Sinh bởi `save_raw_dataset` trong [model_audit.py](../../../legacy/model_audit.py). **Why**: Đảm bảo tái lập và phát hiện giả mạo dữ liệu khi nạp lại. |
| [nb_4/metrics.json](nb_4/metrics.json), [nb_6/metrics.json](nb_6/metrics.json), [nb_8/metrics.json](nb_8/metrics.json), [nb_10/metrics.json](nb_10/metrics.json), [nb_14/metrics.json](nb_14/metrics.json), [nb_18/metrics.json](nb_18/metrics.json) | **What**: Báo cáo JSON chi tiết từng độ phân giải `NB` (bao gồm `term_stops`, `unseen_stops`, `max_step_stops`, `r_hat_min/mean/max`). **How**: Lưu bởi `save_nb_audit_artifacts`. **Why**: Tách riêng chỉ số kiểm định cho từng lưới rời rạc. |
| [q1_coverage_vs_lambda.png](../plots/q1_coverage_vs_lambda.png) | **What**: Biểu đồ 30 điểm `(NB, N)` phủ khít đường lý thuyết $1 - e^{-\lambda}$ theo thang log $\lambda$. **How**: Vẽ bởi `plot_coverage_vs_lambda` trong [audit_plots.py](../../../legacy/audit_plots.py). **Why**: Trả lời trực quan Q1 (cần bao nhiêu mẫu). |
| [q2_model_vs_real_dist.png](../plots/q2_model_vs_real_dist.png) | **What**: 6 tiểu đồ histogram so sánh độ dài `10,000` episodes trong $\hat{P}$ với `10,000` episodes thật. **How**: Vẽ bởi `plot_model_vs_real_distribution` trong [audit_plots.py](../../../legacy/audit_plots.py). **Why**: Trả lời trực quan Q2 (sai số rời rạc hóa vs sụp đổ do thưa mẫu ở `NB=18`). |

## Hiện vật nhị phân được Gitignore (tái sinh cục bộ)

Theo quy tắc `.gitignore` (`/labs/*/experiments/*/results/**/*.npz`), các tệp nhị phân lớn sau không được commit lên Git nhưng sẽ được tái sinh giống từng bit (cùng SHA-256) khi chạy lại CLI:

- `cartpole_500k.npz` (`~14.4 MB`, 500k raw transitions)
- `nb_{4,6,8,10,14,18}/{counts_a0,counts_a1,n_sa}.npz` (ma trận đếm CSR & bảng `N(s, a)`)

## Tái lập

```powershell
python -m labs.lab1_rl_foundations.legacy.run_phase2_audit --sampling uniform --seed 42
```
