# Lab 1 — Chỉ mục kết quả

- **Motivation/Background**: So sánh CartPole DP với Random và đo ảnh hưởng của độ phân giải cùng số mẫu trên cùng cấu hình thống nhất.
- **Purpose**: Chỉ tới số liệu, biểu đồ, cấu hình và các lần chạy dùng trong báo cáo.
- **Overview Pipeline**: Đọc [config_lab1.yaml](../../../configs/config_lab1.yaml) → chạy từng cấu hình → lưu nhật ký → gộp theo seed → xuất bảng và hình.
- **Detailed Plan**: Giao thức, hiện vật, cách tái lập.
- **References**: [Báo cáo Lab 1](../../../docs/reports/ANALYSIS_ANSWERS.md), [báo cáo Phase 2](../../../docs/phases/PHASE2_REPORT.md), [cấu hình thống nhất](../../../configs/config_lab1.yaml), [trình chạy nghiên cứu](../../../legacy/run_study.py).
- **Created**: 2026-12-10T23:31:00+07:00
- **Last Updated**: 2026-12-15T08:33:00+07:00

---

## Giao thức chung

**5W1H.** Đo return, mức phân tán, độ phủ, sai số mô hình và chi phí VI/PI để trả lời câu hỏi của Lab 1. Chạy ngày `14/12/2026` trên CPU Windows với Python `3.13.14`, Gymnasium `1.4.0`, NumPy `2.5.1`, Matplotlib `3.11.0`, PyTorch `2.15.0`. Nhóm Lab 1 thực hiện với cấu hình thống nhất [config_lab1.yaml](../../../configs/config_lab1.yaml): 3 base seeds `[42, 10042, 20042]` (không giao nhau `reset_seed` ở mọi giai đoạn) trên 11 tổ hợp độ phân giải/ngân sách (`33` lượt chạy), biên rời rạc hóa theo `observation_space` mặc định Gymnasium `[-4,8; -4,0; -0,41888; -4,0]` đến `[4,8; 4,0; 0,41888; 4,0]`. Cấu hình tham chiếu dùng `10` bins và `2.000` episode thu mẫu. Mỗi seed có `100` episode đánh giá cho từng policy (trùng khớp tuyệt đối với [Phase 1](../../random_baseline/results/README.md)) và `100` episode riêng để đo độ khớp mô hình. Mỗi khảo sát giữ nguyên yếu tố còn lại. Thanh sai số trên biểu đồ biểu thị một SD mẫu giữa các seed.

| Hiện vật | Nội dung và cách đọc |
|---|---|
| [study_runs.csv](study_runs.csv) | Một dòng mỗi cấu hình và seed (33 dòng dữ liệu). Cột `run` trỏ tới đường dẫn tương đối để đối chiếu từng log, checkpoint, lịch sử và mô hình |
| [study_summary.json](study_summary.json) | Cấu hình so sánh (kèm `discretization_low/high` và `seeds`), môi trường chạy, danh mục run, trung bình, SD mẫu và số seed dùng cho mỗi thống kê. Thời gian bộ giải tính theo giây |
| [discrete_state_space_table.csv](discrete_state_space_table.csv) | **What**: Bảng chỉ số trạng thái rời rạc (`state_id 0..9999 ↔ 4 chỉ số bin ↔ 4 khoảng vật lý`) và thống kê thực tế (`total_visits`, `count_a0/a1`, `mean_reward`, `top_next`, `top_p`, `top_p_cont`) cho toàn bộ `207` trạng thái được thăm + 2 đầu mút `0`/`9999` (`209` dòng, tổng `46.087` transitions). **How**: Xuất tự động bởi `export_discrete_state_table` từ `empirical_mdp.npz` của run tham chiếu (`seed=42`, `10` bins, `2.000` ep). **Why**: Bảng mẫu đọc trực tiếp chứng minh Mục 4.2–4.3 mà không cần mở file nhị phân `.npz` |
| [CartPole Random](../plots/cartpole_random.png), [MountainCar Random](../plots/mountaincar_random.png) | Return từng episode và trung bình trượt 10 episode tại base seed 42 (`reset_seed = 300042` / `400042`) |
| [So sánh Random, VI và PI](../plots/cartpole_comparison.png) | Return trung bình trượt theo thứ tự đánh giá tại base seed 42 với cùng reset CartPole cho cả ba policy |
| [Hội tụ DP](../plots/dp_convergence.png) | Bellman residual theo số backup tại base seed 42, cùng ngưỡng dừng `1e-5` |
| [Khảo sát số bins](../plots/bin_sweep.png), [khảo sát ngân sách](../plots/sample_budget_sweep.png) | Return, tỷ lệ phủ lưới, top-1 trên dữ liệu giữ lại và thời gian lập kế hoạch |

## Tái lập

Từ gốc repo, chạy `python -m labs.lab1_rl_foundations.legacy.run_study`. Thêm `--resume` để tái sử dụng cấu hình đã chạy và tiếp tục các lượt bị ngắt. Đường dẫn trong CSV là tương đối so với thư mục thí nghiệm. Git theo dõi bảng và biểu đồ tổng hợp. Log, mô hình thưa và checkpoint nằm trong thư mục `runs/` được tạo tại máy chạy.

Ở mỗi run, `empirical_mdp.npz` có một dòng trên mỗi cặp quan sát trong `pairs` và một dòng mỗi cạnh trong `successors`, theo thứ tự state, action, next state. `counts` và `mean_reward` cùng thứ tự với `pairs`. Các xác suất và số đếm cạnh cùng thứ tự với `successors`. File `summary.json` mô tả các số liệu có thể đọc độc lập. Checkpoint chứa cả hai policy và bảng giá trị sau công đoạn đánh giá.
