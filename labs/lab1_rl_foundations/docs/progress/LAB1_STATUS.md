# Trạng thái Lab 1

- **Motivation/Background**: Ghi lại phạm vi đã hoàn thành, bằng chứng kiểm thử và đường dẫn báo cáo cho cả 3 phase của Lab 1.
- **Purpose**: Tóm tắt trạng thái nghiệm thu của `lab1_rl_foundations` sau khi chuẩn hóa Phase 1, Phase 2 và hoàn tất báo cáo audit chính thức.
- **Overview Pipeline**: Khảo sát → triển khai Phase 1–3 chuẩn hóa (gồm Phase 3 CSR DP & 3-Seed Study) → thực nghiệm → kiểm thử tự động → báo cáo Markdown/HTML/Notebook & audit.
- **Detailed Plan**: Ma trận nghiệm thu và lệnh xác minh.
- **References**: [Đề bài Lab 1](../REQUIREMENT.md), [Kiến thức tối thiểu Lab 1](../LAB1_KNOWLEDGE.md), [Thiết kế Lab 1](../phases/01_LAB1_FOUNDATIONS.md), [báo cáo Phase 1](../phases/PHASE1_REPORT.md), [báo cáo Phase 2](../phases/PHASE2_REPORT.md), [báo cáo Phase 3 CSR DP](../phases/PHASE3_REPORT.md), [Q&A vấn đáp](../QUESTIONS.md), [báo cáo tổng hợp Markdown](../reports/FINAL_REPORT.md), [slide thuyết trình HTML](../presentation/FINAL_REPORT_SLIDE.html), [bản đồ Input/Output & artifact](../INPUT_OUTPUT.md), [báo cáo đầy đủ Study 3-seed](../reports/ANALYSIS_ANSWERS.md), [báo cáo Audit chính thức](../../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md).
- **Created**: 2026-12-10T23:31:00+07:00
- **Last Updated**: 2026-12-21T13:28:00+07:00

`[STATUS: COMPLETED]`

---

| Yêu cầu | Bằng chứng |
| :--- | :--- |
| **Phase 1:** Inspect 2 môi trường, HUD demos & 5 video (gồm 3 chế độ `default`/`relaxed`/`no_truncate`), Random Agent (`200` ep, `seed=42`, `window=20`) & 2 biểu đồ learning curve | [phase1_random_baseline.py](../../legacy/phase1_random_baseline.py), [demo_cartpole_hud.py](../../legacy/demo_cartpole_hud.py), [demo_mountaincar_hud.py](../../legacy/demo_mountaincar_hud.py), [demo_cartpole_hud_config_terminate.py](../../legacy/demo/demo_cartpole_hud_config_terminate.py), [demo_mountain_car_hud_config_terminate.py](../../legacy/demo/demo_mountain_car_hud_config_terminate.py), [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md), [chỉ mục Phase 1](../../experiments/random_baseline/results/README.md), [phase1_summary.json](../../experiments/random_baseline/results/phase1_summary.json) |
| **Phase 2:** Mô hình hóa MDP, rời rạc hóa + bảng chỉ số `0..9999 + TERM`, ước lượng CSR $\hat{P}, \hat{R}$ từ `500,000` mẫu & kiểm định Q1/Q2 (không DP/VI) | [model_audit.py](../../legacy/model_audit.py), [audit_plots.py](../../legacy/audit_plots.py), [run_phase2_audit.py](../../legacy/run_phase2_audit.py), [PHASE2_REPORT.md](../phases/PHASE2_REPORT.md), [chỉ mục Phase 2](../../experiments/phase2_model_audit/results/README.md), [summary.csv](../../experiments/phase2_model_audit/results/summary.csv) |
| **Phase 3 (CSR DP trên Phase 2):** Toy MDP gate, `VI` vs `PI-iter` vs `PI-spsolve` (3 subprocess đo OS Peak RSS), đánh giá `100` ep thật (`329.23` vs `22.26`), Q&A, HTML & Notebook | [phase3_dp_core.py](../../legacy/phase3_dp_core.py), [phase3_dp_plots.py](../../legacy/phase3_dp_plots.py), [run_phase3_dp.py](../../legacy/run_phase3_dp.py), [PHASE3_REPORT.md](../phases/PHASE3_REPORT.md), [QUESTIONS.md](../QUESTIONS.md), [FINAL_REPORT_SLIDE.html](../presentation/FINAL_REPORT_SLIDE.html), [01_lab1_foundations_walkthrough.ipynb](../../notebooks/01_lab1_foundations_walkthrough.ipynb), [chỉ mục Phase 3 CSR](../../experiments/phase3_dp/results/README.md) |
| **Phase 3 (3-Seed Study):** Value Iteration, Policy Iteration, checkpoint phục hồi (`--resume`), Study 33 runs 3-seed & phân tích 5W1H | [config_lab1.yaml](../../configs/config_lab1.yaml), [run_lab1.py](../../legacy/run_lab1.py), [run_study.py](../../legacy/run_study.py), [study_summary.json](../../experiments/lab1_foundations/results/study_summary.json), [ANALYSIS_ANSWERS.md](../reports/ANALYSIS_ANSWERS.md) |
| **Kiểm thử & Báo cáo Audit chính thức:** Smoke test Archetype B + Unit/Artifact integrity tests | [test_demo_configs.py](../../tests/test_demo_configs.py), [test_phase2_audit.py](../../tests/test_phase2_audit.py), [test_phase3_dp.py](../../tests/test_phase3_dp.py), [test_pipeline.py](../../tests/test_pipeline.py), [AUDIT_LAB1_PHASE1_PHASE2.md](../../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [INPUT_OUTPUT.md](../INPUT_OUTPUT.md) |
| **AI usage log** | [Huy](../../../../docs/AI-Human-logs/huy.md), [Thanh](../../../../docs/AI-Human-logs/thanh.md), [Nhật](../../../../docs/AI-Human-logs/nhat.md) |

Xác minh bằng `python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu" -v` (**`31 passed`**) và `python -c "import src, labs; print('Imports OK')"` trên môi trường CPU Windows (`Python 3.13.14`, `gymnasium==1.4.0`, `numpy==2.5.1`, `scipy==1.18.0`, `matplotlib==3.11.0`, `psutil==7.2.2`, `torch==2.15.0`).
