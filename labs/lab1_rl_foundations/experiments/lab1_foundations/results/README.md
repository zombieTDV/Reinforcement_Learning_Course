# Lab 1 — Chỉ mục kết quả

- **Motivation/Background**: So sánh CartPole DP với Random và đo ảnh hưởng của độ phân giải cùng số mẫu.
- **Purpose**: Chỉ tới số liệu, biểu đồ, cấu hình và các lần chạy dùng trong báo cáo.
- **Overview Pipeline**: Chạy từng cấu hình → lưu nhật ký → gộp theo seed → xuất bảng và hình.
- **Detailed Plan**: Giao thức, hiện vật, cách tái lập.
- **References**: [Báo cáo Lab 1](../../../docs/ANALYSIS_ANSWERS.md), [cấu hình](../../../configs/config_lab1.yaml), [trình chạy nghiên cứu](../../../src/run_study.py).
- **Created**: 2026-12-10T23:31:00+07:00
- **Last Updated**: 2026-12-10T23:31:00+07:00

---

## Giao thức chung

**5W1H.** Đo return, mức phân tán, độ phủ, sai số mô hình và chi phí VI/PI để trả lời câu hỏi của Lab 1. Chạy ngày 10/12/2026 trên CPU Windows với Python 3.12 và Gymnasium 1.4.0. Nhóm Lab 1 thực hiện bài với hỗ trợ Codex. Nghiên cứu gồm seed 42, 123, 2026 trên 11 tổ hợp độ phân giải/ngân sách. Cấu hình tham chiếu dùng 10 bins và 2.000 episode thu mẫu. Mỗi seed có 100 episode đánh giá cho từng policy và 100 episode riêng để đo độ khớp mô hình. Mỗi khảo sát giữ nguyên yếu tố còn lại. Thanh sai số trên biểu đồ biểu thị một SD mẫu giữa các seed. Ước lượng trên từng seed có trọng số bằng nhau trong bảng gộp.

| Hiện vật | Nội dung và cách đọc |
|---|---|
| [study_runs.csv](study_runs.csv) | Một dòng mỗi cấu hình và seed. Cột `run` trỏ tới đường dẫn tương đối để đối chiếu từng log, checkpoint, lịch sử và mô hình |
| [study_summary.json](study_summary.json) | Cấu hình so sánh, môi trường chạy, danh mục run, trung bình, SD mẫu và số seed dùng cho mỗi thống kê. Thời gian bộ giải tính theo giây |
| [CartPole Random](../plots/cartpole_random.png), [MountainCar Random](../plots/mountaincar_random.png) | Return từng episode và trung bình trượt 10 episode tại seed 42 |
| [So sánh Random, VI và PI](../plots/cartpole_comparison.png) | Return trung bình trượt theo thứ tự đánh giá tại seed 42 với cùng reset CartPole cho cả ba policy |
| [Hội tụ DP](../plots/dp_convergence.png) | Bellman residual theo số backup tại seed 42, cùng ngưỡng dừng |
| [Khảo sát số bins](../plots/bin_sweep.png), [khảo sát ngân sách](../plots/sample_budget_sweep.png) | Return, tỷ lệ phủ lưới, top-1 trên dữ liệu giữ lại và thời gian lập kế hoạch |

## Tái lập

Từ gốc repo, chạy `python -m labs.lab1_rl_foundations.src.run_study`. Thêm `--resume` để tái sử dụng cấu hình đã chạy và tiếp tục các lượt bị ngắt. Đường dẫn trong CSV là tương đối so với thư mục thí nghiệm. Git theo dõi bảng và biểu đồ tổng hợp. Log, mô hình thưa và checkpoint nằm trong thư mục run được tạo tại máy chạy.

Ở mỗi run, `empirical_mdp.npz` có một dòng trên mỗi cặp quan sát trong `pairs` và một dòng mỗi cạnh trong `successors`, theo thứ tự state, action, next state. `counts` và `mean_reward` cùng thứ tự với `pairs`. Các xác suất và số đếm cạnh cùng thứ tự với `successors`. File `summary.json` mô tả các số liệu có thể đọc độc lập. Checkpoint chứa cả hai policy và bảng giá trị sau công đoạn đánh giá.
