# Trạng thái Lab 1

- **Motivation/Background**: Ghi lại phạm vi đã hoàn thành và cách kiểm tra.
- **Purpose**: Tóm tắt trạng thái triển khai theo thiết kế Lab 1.
- **Overview Pipeline**: Khảo sát → triển khai → thực nghiệm → kiểm tra → báo cáo.
- **Detailed Plan**: Ma trận nghiệm thu và lệnh xác minh.
- **References**: [Thiết kế Lab 1](../phases/01_LAB1_FOUNDATIONS.md), [báo cáo](../ANALYSIS_ANSWERS.md).
- **Created**: 2026-12-10T23:31:00+07:00
- **Last Updated**: 2026-12-10T23:31:00+07:00

---

[STATUS: COMPLETED]

| Yêu cầu | Bằng chứng |
|---|---|
| Inspect hai môi trường, Random Agent và moving average | [Hướng dẫn](../../README.md), [đồ thị](../../experiments/lab1_foundations/results/README.md) |
| Lập mô hình thưa, giải VI/PI, checkpoint có thể phục hồi | [CLI Lab 1](../../src/run_lab1.py), [kiểm tra khôi phục](../../tests/test_pipeline.py) |
| Khảo sát độ phân giải, ngân sách và phân tích 5W1H | [Dữ liệu](../../experiments/lab1_foundations/results/study_summary.json), [báo cáo](../ANALYSIS_ANSWERS.md) |
| AI usage log | [Nhật](../../../../docs/AI-Human-logs/nhat.md), [Huy](../../../../docs/AI-Human-logs/huy.md), [Thành](../../../../docs/AI-Human-logs/thanh.md) |

Xác minh bằng `python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu"`, `ruff check src labs tests` và `uv pip check --python .venv/Scripts/python.exe` trong môi trường Python 3.12. Đợt nghiên cứu xuất 33 lượt chạy hoàn chỉnh.
