# Lab 1 — Thiết kế và tiêu chí nghiệm thu

- **Motivation/Background**: Lab 1 minh họa cách dùng dữ liệu tương tác để lập kế hoạch trên CartPole.
- **Purpose**: Xác định giao thức thí nghiệm và những sản phẩm cần nộp.
- **Overview Pipeline**: Inspect môi trường → baseline → lấy mẫu → lập kế hoạch → đánh giá → phân tích.
- **Detailed Plan**: Mô hình, giao thức so sánh, tiêu chí nghiệm thu.
- **References**: [Đề Lab 1](../../../../docs/assignments/Lab1.pdf), [thiết kế repo](../../../../docs/DESIGN.md).
- **Created**: 2026-12-10T23:24:00+07:00
- **Last Updated**: 2026-12-10T23:24:00+07:00

---

[STATUS: ACTIVE]

## Thiết kế

- Chạy Random Agent trên cả hai môi trường. Giữ luồng seed thu mẫu, kiểm định mô hình và đánh giá policy tách biệt. Dùng cùng các reset seed của CartPole cho Random, VI và PI.
- Lưu riêng xác suất chuyển trạng thái và xác suất chuyển còn tiếp diễn. Bước thất bại vẫn nhận reward từ Gymnasium, sau đó giá trị tiếp diễn bằng 0. TimeLimit dừng rollout nhưng không đổi động lực CartPole dùng trong backup.
- So sánh số bins với cùng ngân sách và cùng dữ liệu mẫu. So sánh ngân sách tại 10 bins bằng các tiền tố của cùng một luồng thu mẫu. Báo cáo theo seed, sai số dự đoán, độ phủ, reward, độ phân tán và chi phí lập kế hoạch.
- Lưu cấu hình, policy, giá trị, mô hình, số liệu, log và biểu đồ. Checkpoint phục hồi từ ranh giới mỗi công đoạn. Dùng cùng MDP và tiêu chí dừng để so sánh hai bộ giải.

## Nghiệm thu

Chạy bài đầy đủ với ít nhất 100 episode cho mỗi baseline và policy mỗi seed. Đánh giá các policy DP trên Gymnasium thực và kiểm tra mức cải thiện so với Random. Đối chiếu báo cáo với dữ liệu gốc và chạy kiểm tra repo.
