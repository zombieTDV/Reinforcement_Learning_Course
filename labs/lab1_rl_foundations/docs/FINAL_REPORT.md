# Lab 1 — Báo Cáo Tổng Hợp Trạng Thái, Chỉ Mục Báo Cáo & Bản Đồ Artifact (`FINAL_REPORT.md`)

- **Motivation/Background**: Đề bài Lab 1 được chia thành 3 phase theo [QUESTION.md](QUESTION.md#6-phân-chia-3-phase) để phân công nhóm, với yêu cầu mỗi bước đều có câu chuyện trình bày, con số chứng minh và câu trả lời đầy đủ cho các câu hỏi lý thuyết. Hiện mã nguồn, thực nghiệm và tài liệu nằm rải rác giữa phần chạy độc lập của Phase 1 và bộ nghiên cứu tổng hợp toàn Lab 1.
- **Purpose**: Rà soát trung thực trạng thái hoàn thành của cả 3 phase so với yêu cầu trong [QUESTION.md](QUESTION.md), đồng thời lập chỉ mục báo cáo, danh mục artifact và bản đồ Input → Xử lý → Output cho toàn bộ `lab1_rl_foundations`.
- **Overview Pipeline**: Đối chiếu [QUESTION.md](QUESTION.md) → kiểm tra mã nguồn ([src/](../src/)), kiểm thử ([tests/](../tests/)), cấu hình ([config_lab1.yaml](../configs/config_lab1.yaml)), dữ liệu thực nghiệm ([experiments/](../experiments/)) và tài liệu ([PHASE1_REPORT.md](PHASE1_REPORT.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md), [LAB1_STATUS.md](progress/LAB1_STATUS.md)) → tổng hợp bảng trạng thái, 5W1H và danh sách tồn đọng.
- **Detailed Plan**: §1 Tổng quan trạng thái 3 Phase; §2 Chỉ mục Báo cáo (Report Index); §3 Bản đồ Input → Xử lý → Output & Chỉ mục Artifact; §4 Rà soát chi tiết từng Phase (Phase 1, Phase 2, Phase 3); §5 Từ điển chỉ số (5W1H); §6 Tồn đọng & Hành động đề xuất trước khi nộp; §7 Lệnh tái lập & kiểm chứng.
- **References**: [QUESTION.md](QUESTION.md), [Lab1.pdf](../../../docs/assignments/Lab1.pdf), [DEFINE.md](../../../docs/DEFINE.md), [DESIGN.md](../../../docs/DESIGN.md), [01_LAB1_FOUNDATIONS.md](phases/01_LAB1_FOUNDATIONS.md), [LAB1_STATUS.md](progress/LAB1_STATUS.md), [PHASE1_REPORT.md](PHASE1_REPORT.md), [PHASE2_REPORT.md](PHASE2_REPORT.md), [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md), [RESULTS_REPORTING.md](../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-14T13:55:00+07:00
- **Last Updated**: 2026-12-14T14:15:00+07:00

---

[STATUS: ACTIVE]

## Table of Contents

- [1. Tổng quan trạng thái 3 Phase](#1-tổng-quan-trạng-thái-3-phase)
- [2. Chỉ mục Báo cáo (Report Index)](#2-chỉ-mục-báo-cáo-report-index)
- [3. Bản đồ Input → Xử lý → Output & Chỉ mục Artifact](#3-bản-đồ-input--xử-lý--output--chỉ-mục-artifact)
  - [3.1. Ma trận Input / Script / Output theo từng Phase](#31-ma-trận-input--script--output-theo-từng-phase)
  - [3.2. Chỉ mục Artifact đã lưu trên Git (Committed)](#32-chỉ-mục-artifact-đã-lưu-trên-git-committed)
  - [3.3. Artifact Runtime (Sinh khi chạy local, bị `.gitignore`)](#33-artifact-runtime-sinh-khi-chạy-local-bị-gitignore)
- [4. Rà soát chi tiết từng Phase](#4-rà-soát-chi-tiết-từng-phase)
  - [4.1. Phase 1 — Mục 1 đến Mục 3 (Cài đặt, Khảo sát môi trường, Random Agent)](#41-phase-1--mục-1-đến-mục-3-cài-đặt-khảo-sát-môi-trường-random-agent)
  - [4.2. Phase 2 — Mục 4.1 đến Mục 4.3 (MDP, Rời rạc hóa, Ước lượng Model-Based MDP)](#42-phase-2--mục-41-đến-mục-43-mdp-rời-rạc-hóa-ước-lượng-model-based-mdp)
  - [4.3. Phase 3 — Mục 4.4 đến hết Mục 5 (Dynamic Programming, Đánh giá & Bản chất thuật toán)](#43-phase-3--mục-44-đến-hết-mục-5-dynamic-programming-đánh-giá--bản-chất-thuật-toán)
- [5. Từ điển chỉ số (5W1H Metric Description Pairs)](#5-từ-điển-chỉ-số-5w1h-metric-description-pairs)
- [6. Tồn đọng, Rủi ro & Hành động đề xuất trước khi nộp](#6-tồn-đọng-rủi-ro--hành-động-đề-xuất-trước-khi-nộp)
- [7. Lệnh tái lập & Kiểm chứng](#7-lệnh-tái-lập--kiểm-chứng)

---

## 1. Tổng quan trạng thái 3 Phase

Theo phân công tại [QUESTION.md §6](QUESTION.md#6-phân-chia-3-phase), toàn bộ mã nguồn, bộ thí nghiệm 33 lượt chạy và câu trả lời lý thuyết cho Lab 1 đã được triển khai trên nhánh `LAB1` (`HEAD: 1f1dc43`). Sau khi cập nhật commit `a311350` / `1f1dc43`, **Phase 1 và Phase 2 đều đã có báo cáo dẫn chuyện riêng**, chỉ còn **Phase 3** chưa tách file báo cáo thuyết trình độc lập:

| Phase | Phạm vi theo [QUESTION.md](QUESTION.md) | Code & Test | Số liệu & Biểu đồ | Trả lời câu hỏi | Báo cáo câu chuyện riêng | Trạng thái tổng thể |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1** | Mục 1–3: Cài đặt thư viện, khảo sát `CartPole-v1` & `MountainCar-v0`, Random Agent (`≥ 100` ep) | Hoàn tất ([run_random.py](../src/run_random.py)) | Đầy đủ (`600` ep / 3 seeds + trace từng bước) | Đủ 9/9 câu | Đã có ([PHASE1_REPORT.md](PHASE1_REPORT.md)) | **HOÀN THÀNH ĐẦY ĐỦ** |
| **Phase 2** | Mục 4.1–4.3: Mô hình hóa MDP, State Discretization, Model-Based MDP từ Samples | Hoàn tất ([discretized_mdp.py](../src/discretized_mdp.py)) | Đầy đủ (reference + bin sweep + budget sweep + ví dụ ô `5455` có kiểm chứng) | Đủ 6/6 câu ([PHASE2_REPORT.md](PHASE2_REPORT.md) & [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md)) | Đã có ([PHASE2_REPORT.md](PHASE2_REPORT.md)) | **HOÀN THÀNH ĐẦY ĐỦ** *(cần cập nhật AI log tác giả)* |
| **Phase 3** | Mục 4.4–4.5 & Mục 5: Value Iteration, Policy Iteration, so sánh DP vs Random, bản chất DP | Hoàn tất ([dynamic_programming.py](../src/dynamic_programming.py), [run_lab1.py](../src/run_lab1.py), [run_study.py](../src/run_study.py)) | Đầy đủ (33/33 runs hội tụ, 4 biểu đồ chính) | Đủ 5/5 câu + 3 tiêu chí (trong [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md)) | **Chưa tách file riêng** (đang gộp §2, §5, §6) | **ĐẠT KỸ THUẬT · THIẾU REPORT RIÊNG** |

> [!NOTE]
> **Kết luận rà soát nhanh:** Về mặt kỹ thuật (code, dữ liệu thực nghiệm, biểu đồ và nội dung trả lời toàn bộ câu hỏi trong đề), **cả 3 phase đã đạt 100% yêu cầu của đề bài**. Về hồ sơ thuyết trình theo [QUESTION.md §6](QUESTION.md#6-phân-chia-3-phase), **Phase 1** ([PHASE1_REPORT.md](PHASE1_REPORT.md)) và **Phase 2** ([PHASE2_REPORT.md](PHASE2_REPORT.md)) đã hoàn thành đầy đủ (100% số liệu, công thức và liên kết trong Phase 2 đã được kiểm chứng khớp với dữ liệu gốc); hiện chỉ còn **Phase 3** chưa tách file `PHASE3_REPORT.md` cùng các tồn đọng nhỏ về quản trị/log (xem [§6](#6-tồn-đọng-rủi-ro--hành-động-đề-xuất-trước-khi-nộp)).

---

## 2. Chỉ mục Báo cáo (Report Index)

Tất cả các tài liệu liên quan tới Lab 1, vai trò và trạng thái hiện tại trên nhánh `LAB1`:

| # | Tài liệu | Loại | Phạm vi / Nội dung chính | Trạng thái hiện tại |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [QUESTION.md](QUESTION.md) | Đề bài & Phân công | Yêu cầu chi tiết Mục 1–5 của Lab 1 và quy ước chia 3-phase ở Mục 6 | Đang dùng (`AM` trong Git) |
| 2 | [Lab1.pdf](../../../docs/assignments/Lab1.pdf) | Đề gốc (PDF) | Bản lưu nguyên văn đề thực hành Lab 1 của giảng viên | Lưu trữ gốc |
| 3 | [README.md](../README.md) | Hướng dẫn Lab 1 | Mục tiêu, môi trường, danh sách bài tập, câu hỏi và lệnh tái lập cho cả Phase 1 và Full Lab | Đã cập nhật (`2026-12-13`) |
| 4 | [01_LAB1_FOUNDATIONS.md](phases/01_LAB1_FOUNDATIONS.md) | Đặc tả thiết kế | Giao thức thực nghiệm tách seed, quy tắc TimeLimit/continuation, tiêu chí nghiệm thu | Ghi `[STATUS: ACTIVE]` *(cần đổi sang `COMPLETED`)* |
| 5 | [LAB1_STATUS.md](progress/LAB1_STATUS.md) | Theo dõi tiến độ | Ma trận bằng chứng nghiệm thu và lệnh xác minh (pytest, ruff, pip check) | `[STATUS: COMPLETED]` |
| 6 | [PHASE1_REPORT.md](PHASE1_REPORT.md) | Báo cáo Phase 1 | Kịch bản thuyết trình theo câu chuyện cho Mục 1–3, số liệu 3 seed (`42, 1042, 2042`), trace ví dụ và vấn đáp | Hoàn thiện |
| 7 | [PHASE2_REPORT.md](PHASE2_REPORT.md) | Báo cáo Phase 2 | Kịch bản thuyết trình cho Mục 4.1–4.3: MDP CartPole, mã hóa 10 bins (ô `5455`), ước lượng 5 lần đẩy phải từ trace, bảng bin/budget sweep và phụ lục kiểm chứng PowerShell | Hoàn thiện *(đã audit khớp 100% dữ liệu; vài góp ý nhỏ 5W1H)* |
| 8 | [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md) | Báo cáo tổng hợp Lab 1 | Trả lời đầy đủ toàn bộ câu hỏi Mục 1–5 kèm bảng 5W1H cho Random, Bin Sweep, Sample Budget, VI vs PI và tính khả thi | Hoàn thiện |
| 9 | [results/README.md](../experiments/lab1_foundations/results/README.md) | Chỉ mục kết quả | Mô tả 5W1H giao thức study 33 runs, bảng chỉ mục toàn bộ file CSV/JSON/PNG và cấu trúc `empirical_mdp.npz` | Hoàn thiện |
| 10 | [FINAL_REPORT.md](FINAL_REPORT.md) | Báo cáo rà soát tổng | Tài liệu này: tổng hợp trạng thái 3 phase, chỉ mục report, bản đồ Input/Output/Artifact và tồn đọng | `[STATUS: ACTIVE]` |
| 11 | [thanh.md](../../../docs/AI-Human-logs/thanh.md) | Nhật ký AI–Human | Ghi nhận 2 phiên hỗ trợ Codex cho Lab 1 và Phase 1 *(chờ thành viên xác nhận đóng góp cá nhân)* | Cần cập nhật đóng góp cá nhân |
| 12 | [nhat.md](../../../docs/AI-Human-logs/nhat.md) | Nhật ký AI–Human | Tác giả commit `a311350` ([PHASE2_REPORT.md](PHASE2_REPORT.md)), nhưng file log hiện vẫn là template trống | Cần điền log AI–Human cho Phase 2 |
| 13 | [AI-Human-logs/README.md](../../../docs/AI-Human-logs/README.md) | Chỉ mục log nhóm | Danh sách log 7 thành viên; hiện mới gán phạm vi Lab 1 cho `Thanh`, `Nhat` và 5 thành viên còn lại vẫn ghi `[TBD]` | Cần bổ sung phân công nhóm |

---

## 3. Bản đồ Input → Xử lý → Output & Chỉ mục Artifact

### 3.1. Ma trận Input / Script / Output theo từng Phase

| Phase | Input (File & Nguồn đầu vào) | Module / Script xử lý | Output Committed (theo dõi trong Git) | Output Runtime (tạo trong `runs/`, bị `.gitignore`) |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1**<br>(Mục 1–3) | • [base.txt](../../../requirements/base.txt), [pyproject.toml](../../../pyproject.toml)<br>• Gymnasium envs: `CartPole-v1`, `MountainCar-v0`<br>• CLI flags: `--env both --episodes 100 --seeds 42 1042 2042` | • [env_inspection.py](../src/env_inspection.py)<br>• [random_agent.py](../src/random_agent.py)<br>• [reporting.py](../src/reporting.py) (`reward_stats`, `plot_baseline`)<br>• [run_random.py](../src/run_random.py)<br>• [run_logger.py](../../../src/utils/run_logger.py) | • [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json)<br>• [first_episode_trace.json](../experiments/random_baseline/results/first_episode_trace.json)<br>• [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png)<br>• [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png)<br>• [PHASE1_REPORT.md](PHASE1_REPORT.md) | Trong `experiments/random_baseline/runs/<ts>_<run_name>/`:<br>• `logs/<name>.log`<br>• `metrics/<name>_config.json`<br>• `metrics/<name>_history.jsonl`<br>• `metrics/summary.json`<br>• `metrics/first_episode_trace.json`<br>• `plots/<env>_rewards.png`<br>• `runs/registry.json` |
| **Phase 2**<br>(Mục 4.1–4.3) | • [config_lab1.yaml](../configs/config_lab1.yaml) (`bins_per_dimension: 10`, `model_collection_episodes: 2000`, `model_validation_episodes: 100`)<br>• [first_episode_trace.json](../experiments/random_baseline/results/first_episode_trace.json) *(đầu vào ví dụ mã hóa & đếm transition trong [PHASE2_REPORT.md](PHASE2_REPORT.md))*<br>• Gymnasium env: `CartPole-v1`<br>• Sweep grids trong [run_study.py](../src/run_study.py): `bins=(6,8,10,12,14,18)`, `budgets=(250,500,1000,2000,4000,8000)`, `seeds=(42,123,2026)` | • [config.py](../src/config.py)<br>• [discretized_mdp.py](../src/discretized_mdp.py) (`CartPoleDiscretizer`, `EmpiricalMDP`, `collect_empirical_model`, `evaluate_model_fit`)<br>• [reporting.py](../src/reporting.py) (`save_empirical_model`)<br>• [run_lab1.py](../src/run_lab1.py) (Stage 1: `model`)<br>• [run_study.py](../src/run_study.py) | • [PHASE2_REPORT.md](PHASE2_REPORT.md)<br>• [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv) *(cột `states`, `transitions`, `observed_*`, `pair_coverage`, `held_out_*`, `dense/sparse_bytes`)*<br>• [study_summary.json](../experiments/lab1_foundations/results/study_summary.json) *(phần `reference`, `bin_sweep`, `sample_budget_sweep`)*<br>• [bin_sweep.png](../experiments/lab1_foundations/plots/bin_sweep.png)<br>• [sample_budget_sweep.png](../experiments/lab1_foundations/plots/sample_budget_sweep.png)<br>• [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md) (§3, §4) | Trong `experiments/lab1_foundations/runs/<ts>_lab1_seed<S>_bins<B>_model<N>_<uid>/`:<br>• `metrics/empirical_mdp.npz` *(bảng thưa `pairs`, `counts`, `mean_reward`, `successors`, `transition_probability`, `continuation_probability`)*<br>• `checkpoints/<name>_last.pt` *(lưu sau Stage 1: `model`)*<br>• `metrics/<name>_config.json` |
| **Phase 3**<br>(Mục 4.4–4.5 & Mục 5) | • [config_lab1.yaml](../configs/config_lab1.yaml) (`gamma: 0.99`, `tolerance: 1e-5`, `max_vi_sweeps: 2000`, `max_pi_iterations: 100`, `max_policy_evaluation_sweeps: 2000`, `evaluation_episodes: 100`)<br>• `EmpiricalMDP` sinh từ Phase 2<br>• Gymnasium envs: `CartPole-v1` (paired resets), `MountainCar-v0` | • [dynamic_programming.py](../src/dynamic_programming.py) (`BellmanModel`, `solve_vi`, `solve_pi`, `value_iteration`, `policy_iteration`)<br>• [random_agent.py](../src/random_agent.py) (`rollouts` với policy)<br>• [reporting.py](../src/reporting.py) (`plot_returns`, `plot_convergence`)<br>• [run_lab1.py](../src/run_lab1.py) (Stage 2–4: `value_iteration`, `policy_iteration`, `evaluation`)<br>• [run_study.py](../src/run_study.py) | • [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv) *(cột `value_iteration_*`, `policy_iteration_*`, `*_paired_gain`, `policy_on_observed_states`, `max_value_difference`)*<br>• [study_summary.json](../experiments/lab1_foundations/results/study_summary.json)<br>• [cartpole_random.png](../experiments/lab1_foundations/plots/cartpole_random.png)<br>• [mountaincar_random.png](../experiments/lab1_foundations/plots/mountaincar_random.png)<br>• [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png)<br>• [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png)<br>• [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md) (§2, §5, §6) | Trong `experiments/lab1_foundations/runs/<ts>_<name>/`:<br>• `checkpoints/<name>_best.pt` *(bellman residual thấp nhất)*<br>• `checkpoints/<name>_last.pt` *(sau mỗi stage 1–4, hỗ trợ `--resume`)*<br>• `metrics/dp_trace.json` *(residual theo iteration & backups)*<br>• `metrics/summary.json`<br>• `metrics/<name>_history.jsonl`<br>• `logs/<name>.log`<br>• `plots/*.png` (4 biểu đồ của từng run) |
| **Kiểm thử & Hạ tầng** | • [pytest.ini](../../../pytest.ini), [pyproject.toml](../../../pyproject.toml), [conftest.py](../../../tests/conftest.py) | • [test_smoke.py](../../../tests/test_smoke.py)<br>• [test_foundations.py](../tests/test_foundations.py)<br>• [test_pipeline.py](../tests/test_pipeline.py) | • Không xuất artifact tĩnh (kiểm chứng trực tiếp qua `pytest`, `ruff`, `pip check`) | • Tệp tạm trong `tmp_path` khi chạy test resume |

### 3.2. Chỉ mục Artifact đã lưu trên Git (Committed)

Toàn bộ các artifact dữ liệu và hình ảnh dưới đây đã được xác minh tồn tại vật lý trên đĩa:

| Nhóm | Đường dẫn Artifact | Phase phục vụ | Vai trò / Nội dung chính |
| :--- | :--- | :---: | :--- |
| **Dữ liệu Phase 1** | [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json) | Phase 1 | Thống kê Random Agent cho 3 seed (`42, 1042, 2042`) và gộp 300 ep/env kèm spec 2 môi trường & 5W1H |
| **Dữ liệu Phase 1** | [first_episode_trace.json](../experiments/random_baseline/results/first_episode_trace.json) | Phase 1 | Nhật ký từng bước `(s, a, r, s', terminated, truncated)` của episode 1 (seed 42) trên cả CartPole (30 bước) và MountainCar (200 bước) |
| **Biểu đồ Phase 1** | [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png) | Phase 1 | Return trung bình qua 3 seed (`42, 1042, 2042`) và moving average 10 ep trên `CartPole-v1` |
| **Biểu đồ Phase 1** | [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png) | Phase 1 | Return trung bình qua 3 seed (`42, 1042, 2042`) và moving average 10 ep trên `MountainCar-v0` (phẳng tại `-200`) |
| **Dữ liệu Study** | [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv) | Phase 1, 2, 3 | Bảng chi tiết **33 lượt chạy** (11 cấu hình bin/budget × 3 seeds `42, 123, 2026`), đầy đủ 88 cột chỉ số |
| **Dữ liệu Study** | [study_summary.json](../experiments/lab1_foundations/results/study_summary.json) | Phase 1, 2, 3 | Tổng hợp trung bình & SD mẫu giữa 3 seed cho `reference`, `bin_sweep` và `sample_budget_sweep` kèm 5W1H & runtime |
| **Biểu đồ Study** | [cartpole_random.png](../experiments/lab1_foundations/plots/cartpole_random.png) | Phase 1, 3 | Baseline Random Agent (seed 42, 100 ep + MA 10) trên `CartPole-v1` trong bộ study |
| **Biểu đồ Study** | [mountaincar_random.png](../experiments/lab1_foundations/plots/mountaincar_random.png) | Phase 1 | Baseline Random Agent (seed 42, 100 ep + MA 10) trên `MountainCar-v0` trong bộ study |
| **Biểu đồ Study** | [bin_sweep.png](../experiments/lab1_foundations/plots/bin_sweep.png) | Phase 2, 3 | 4 panel khảo sát số bins (`6..18`): Mean return, độ phủ lưới, Top-1 held-out accuracy, thời gian lập kế hoạch |
| **Biểu đồ Study** | [sample_budget_sweep.png](../experiments/lab1_foundations/plots/sample_budget_sweep.png) | Phase 2, 3 | 4 panel khảo sát ngân sách mẫu (`250..8,000` ep): Mean return, độ phủ lưới, Top-1 held-out accuracy, thời gian lập kế hoạch |
| **Biểu đồ Study** | [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png) | Phase 3 | So sánh moving average 10 ep giữa Random, Value Iteration và Policy Iteration trên cùng reset seeds (seed 42) |
| **Biểu đồ Study** | [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png) | Phase 3 | Đồ thị log–log Bellman optimality residual theo số action-value backups của VI vs PI (seed 42, ngưỡng `1e-5`) |

### 3.3. Artifact Runtime (Sinh khi chạy local, bị `.gitignore`)

Theo [.gitignore](../../../.gitignore#L33-L41) và [LOGGING_CHECKPOINT_RULES.md](../../../agents/rules/LOGGING_CHECKPOINT_RULES.md), các thư mục `runs/` và file trọng số/mô hình nhị phân (`.pt`, `.npz`) **không được commit vào Git** mà tự động sinh khi chạy CLI:
- `labs/lab1_rl_foundations/experiments/random_baseline/runs/<ts>_<name>/` — tạo bởi [run_random.py](../src/run_random.py) (`config.json`, `history.jsonl`, `summary.json`, `first_episode_trace.json`, `logs/*.log`, `plots/*.png`, `registry.json`).
- `labs/lab1_rl_foundations/experiments/lab1_foundations/runs/<ts>_<name>/` — tạo bởi [run_lab1.py](../src/run_lab1.py) và [run_study.py](../src/run_study.py) (`checkpoints/*_best.pt`, `checkpoints/*_last.pt`, `metrics/empirical_mdp.npz`, `metrics/dp_trace.json`, `metrics/summary.json`, `metrics/*_history.jsonl`, `metrics/*_config.json`, `logs/*.log`, `plots/*.png`, `registry.json`).

---

## 4. Rà soát chi tiết từng Phase

### 4.1. Phase 1 — Mục 1 đến Mục 3 (Cài đặt, Khảo sát môi trường, Random Agent)

- **Trạng thái:** **HOÀN THÀNH ĐẦY ĐỦ** (có cả câu chuyện trình bày, ví dụ cụ thể từng bước, số liệu đa seed, biểu đồ và đủ 9 câu trả lời).
- **Câu chuyện trình bày đã xây dựng ([PHASE1_REPORT.md](PHASE1_REPORT.md)):**
  1. **Mục 1 (Cài đặt):** Thiết lập môi trường sạch Python `3.12.13` với `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2` để mô phỏng, tính thống kê và vẽ learning curve.
  2. **Mục 2 (Khảo sát môi trường):** Chạy [env_inspection.py](../src/env_inspection.py) / [run_random.py](../src/run_random.py) kiểm tra không gian quan sát, không gian hành động, quy tắc reward và hai cờ kết thúc (`terminated` vs `truncated`), minh họa bằng episode 1 (seed 42) trong [first_episode_trace.json](../experiments/random_baseline/results/first_episode_trace.json) (CartPole đổ ở bước 30 khi góc cột đạt `-12.33°`, return = `30`; MountainCar dừng ở bước 200 do `truncated=True`, vị trí chỉ tới `-0.43975` so với đích `0.5`).
  3. **Mục 3 (Random Agent ≥ 100 episodes):** Chạy vòng lặp `reset → sample → step` với 3 seed độc lập (`42, 1042, 2042`, 100 episode/seed/môi trường = 600 episodes) để chứng minh không có xu hướng cải thiện theo thời gian và cần một policy học được.

> **5W1H — Phase 1 Random Agent Baseline (Standalone Multi-Seed)**
> - **What**: Tổng reward mỗi episode (`mean_reward`), trung bình nửa đầu vs nửa sau (`first_half_mean` → `second_half_mean`), và tỷ lệ `terminated` / `truncated` trên `CartPole-v1` và `MountainCar-v0`.
> - **Why**: Tạo mốc baseline ngẫu nhiên và kiểm chứng liệu hành vi ngẫu nhiên có cải thiện hoặc hội tụ theo thời gian hay không.
> - **When**: Đo ngày `2026-12-13T02:46:50+07:00`, 3 base seeds `[42, 1042, 2042]`, 100 episodes mỗi seed và mỗi môi trường (`600` episodes tổng).
> - **Where**: [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json), [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png); chạy trên CPU Windows (Python `3.12.13`, Gymnasium `1.4.0`).
> - **Who**: Nhóm Lab 1 (hỗ trợ Codex) — phục vụ trình bày Phase 1 và đánh giá học phần.
> - **How**: `reset(seed = base_seed + ep_idx)`, action RNG khởi tạo từ `base_seed`; biểu đồ lấy trung bình theo chỉ số episode qua 3 seed và làm mượt cửa sổ 10 episode.

| Môi trường | Observation Space | Action Space | Reward / bước | Điều kiện kết thúc | Mean Return (gộp 300 ep) | 50 ep đầu → 50 ep sau | Kết thúc (`term` / `trunc`) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `CartPole-v1` | `Box(4,)` liên tục (`x, ẋ, θ, θ̇`) | `Discrete(2)` rời rạc (trái/phải) | `+1` (gồm bước cuối) | `terminated`: `\|x\| > 2.4` hoặc `\|θ\| > 12°`; `truncated`: `500` bước | **22.57** (SD `12.25`, min `8`, max `87`) | `22.67 → 22.47` *(tăng 1 seed, giảm 2 seed)* | `300 / 0` |
| `MountainCar-v0` | `Box(2,)` liên tục (`x, v`) | `Discrete(3)` rời rạc (trái/thả trôi/phải) | `-1` (gồm bước cuối) | `terminated`: `x ≥ 0.5` và `v ≥ 0`; `truncated`: `200` bước | **-200.00** (SD `0.00`) | `-200.00 → -200.00` | `0 / 300` |

- **Kiểm tra câu hỏi [QUESTION.md](QUESTION.md):** Đủ 5/5 câu Mục 2 và 4/4 câu Mục 3 trong [PHASE1_REPORT.md](PHASE1_REPORT.md) và [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md#1-state-action-reward-và-điều-kiện-kết-thúc).
- **Ghi chú đối chiếu:** Bộ study tổng hợp ([study_summary.json](../experiments/lab1_foundations/results/study_summary.json)) dùng bộ seed khác (`42, 123, 2026`) và cho CartPole Random `21.59 ± 0.97`, MountainCar Random `-200.00 ± 0.00` — nhất quán hoàn toàn về mặt kết luận, nhưng cần nêu rõ sự khác biệt seed khi thuyết trình nối tiếp Phase 1 → Phase 3.

---

### 4.2. Phase 2 — Mục 4.1 đến Mục 4.3 (MDP, Rời rạc hóa, Ước lượng Model-Based MDP)

- **Trạng thái:** **HOÀN THÀNH ĐẦY ĐỦ** (đã có báo cáo dẫn chuyện riêng [PHASE2_REPORT.md](PHASE2_REPORT.md) với ví dụ mã hóa & ước lượng xác suất có lệnh kiểm chứng, khớp `100%` dữ liệu gốc và `14/14` liên kết hợp lệ).
- **Câu chuyện trình bày đã xây dựng ([PHASE2_REPORT.md](PHASE2_REPORT.md)):**
  - **Mục 4.1 (Mô hình hóa MDP):** Xác định $S=(x,\dot{x},\theta,\dot{\theta})$, $A=\{0,1\}$, $P(s'\mid s,a)$, $R=+1$, $\gamma=0.99$, và tách biệt điều kiện thất bại vật lý (`terminated=True`, giá trị tiếp diễn $=0$) với giới hạn thời gian (`truncated=True`, giữ khả năng đi tiếp — kiểm thử tại [test_pipeline.py](../tests/test_pipeline.py#L26-L34)). Giải thích rõ vì sao CartPole không phải MDP hữu hạn và chưa thể áp dụng trực tiếp DP dạng bảng.
  - **Mục 4.2 (Rời rạc hóa):** Lớp `CartPoleDiscretizer` ([discretized_mdp.py](../src/discretized_mdp.py#L30-L54)) chia đều 4 chiều thành `10` bins trên miền `[-4.8, 4.8] × [-4.0, 4.0] × [-0.418, 0.418] × [-4.0, 4.0]` ($10^4 = 10{,}000$ trạng thái, $20{,}000$ cặp $(s,a)$), minh họa trực tiếp bằng quan sát bước 2 của [first_episode_trace.json](../experiments/random_baseline/results/first_episode_trace.json) (`[0.02727, -0.20173, 0.03625, 0.32351]` → bins `(5,4,5,5)` → mã `5455`).
  - **Mục 4.3 (Model-Based MDP từ Samples):** `collect_empirical_model` ([discretized_mdp.py](../src/discretized_mdp.py#L57-L87)) ước lượng $\hat{P}(s'\mid s,a)$, $\hat{P}_{\text{cont}}(s'\mid s,a)$ và $\hat{R}(s,a)$; minh họa bằng 5 lần đẩy phải từ ô `5455` (các bước `[2, 3, 6, 8, 11]` → `{5455: 60%, 5554: 20%, 5465: 20%}`, $\hat{R}=1.0$, kèm phụ lục PowerShell kiểm chứng) và kiểm định bằng `evaluate_model_fit` ([discretized_mdp.py](../src/discretized_mdp.py#L90-L133)) trên 100 episodes held-out độc lập.

> **5W1H — Phase 2 Discretization & Empirical MDP Quality**
> - **What**: Kích thước không gian trạng thái, số transitions, độ phủ lưới (`pair_coverage`), dung lượng lưu trữ đặc vs thưa, và độ khớp mô hình trên tập held-out (`held_out_pair_coverage`, `top1_accuracy`, `brier_score`, `reward_mae`).
> - **Why**: Trả lời các câu hỏi về trade-off số bins (Mục 4.2), nhu cầu số mẫu và độ chính xác của mô hình ước lượng (Mục 4.3).
> - **When**: Đo ngày `2026-12-10T23:30:01+07:00`, 3 seeds `[42, 123, 2026]` (`33` runs hoàn chỉnh).
> - **Where**: [study_summary.json](../experiments/lab1_foundations/results/study_summary.json), [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [bin_sweep.png](../experiments/lab1_foundations/plots/bin_sweep.png), [sample_budget_sweep.png](../experiments/lab1_foundations/plots/sample_budget_sweep.png); chạy trên CPU Windows (Python `3.12.13`, Gymnasium `1.4.0`).
> - **Who**: Nhóm Lab 1 (hỗ trợ Codex) — phục vụ đánh giá học phần.
> - **How**: Thay đổi đơn biến (single-variable): khảo sát bins (`6..18`) giữ cố định `2,000` episodes thu mẫu; khảo sát ngân sách (`250..8,000` ep, dùng tiền tố cùng luồng seed) giữ cố định `10` bins; đánh giá mô hình trên `100` episodes held-out tách seed (`seed + 200_000`).

#### Bảng 4.2a — Cấu hình tham chiếu (10 bins, 2.000 episodes, trung bình ± SD qua 3 seeds)

| Chỉ số | Giá trị (Mean ± SD giữa 3 seeds) | Ý nghĩa chứng minh |
| :--- | :---: | :--- |
| Tổng trạng thái lưới ($10^4$) / Tổng cặp $(s,a)$ | `10,000` / `20,000` | Đúng cấu hình chuẩn đề bài |
| Transitions thu thập | `44,832.33 ± 1,092.43` | ~22.4 bước/episode từ Random policy |
| Trạng thái & cặp $(s,a)$ quan sát được | `182.00 ± 21.79` states · `329.00 ± 36.39` pairs | Độ phủ toàn lưới chỉ `1.65 ± 0.18%` vì Random chỉ quanh vùng khởi tạo |
| Số cạnh chuyển tiếp (`successor_edges`) | `1,322.33 ± 114.12` | Mô hình rất thưa |
| Bộ nhớ tensor đặc (`float64`) vs file thưa (`.npz`) | `1.60 GB` (`1,600,000,000 B`) vs `18.72 KB` (`18,723 B`) | Biểu diễn thưa tiết kiệm ~`85,000×` dung lượng |
| Độ phủ cặp trên held-out (`100` ep) | `99.83 ± 0.10%` | Hầu như mọi cặp gặp khi rollout Random đều đã có trong bảng |
| Held-out Top-1 accuracy / Unseen successor / Brier / Reward MAE | `54.15 ± 0.54%` / `0.69 ± 0.41%` / `0.598 ± 0.003` / `0.000` | Reward ước lượng tuyệt đối chính xác; phân phối bin kế tiếp còn bất định do sai số lượng tử hóa nhưng đủ tốt để lập kế hoạch |

#### Bảng 4.2b — Khảo sát số bins (Mục 4.2, giữ 2.000 ep) & Ngân sách mẫu (Mục 4.3, giữ 10 bins)

| Khảo sát Bins (2.000 ep) | Trạng thái ($b^4$) | Phủ lưới (%) | Held-out Top-1 (%) | Return VI | Khảo sát Ngân sách (10 bins) | Transitions (TB) | Phủ held-out (%) | Brier | Return VI |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6` | `1,296` | `4.75` | `64.93` | `169.26` | `250` ep | `5,533` | `98.59` | `0.619` | `146.65` |
| `8` | `4,096` | `2.52` | `57.18` | `159.22` | `500` ep | `10,989` | `99.16` | `0.606` | `165.63` |
| `10` *(ref)* | `10,000` | `1.65` | `54.15` | `168.14` | `1,000` ep | `22,415` | `99.62` | `0.602` | `179.72` |
| `12` | `20,736` | `1.06` | `49.74` | **`184.37`** | `2,000` ep *(ref)* | `44,832` | `99.83` | `0.598` | `168.14` |
| `14` | `38,416` | `0.82` | `46.69` | `176.82` | `4,000` ep | `89,471` | `99.93` | `0.597` | `186.28` |
| `18` | `104,976` | `0.49` | `47.33` | `175.35` | `8,000` ep | `177,880` | `99.93` | `0.596` | **`197.16`** |

- **Kiểm tra câu hỏi [QUESTION.md](QUESTION.md):** Đủ 6/6 câu hỏi (2 câu 4.1, 2 câu 4.2, 2 câu 4.3) đã được trả lời đầy đủ trong cả [PHASE2_REPORT.md](PHASE2_REPORT.md) và [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md#3-mdp-của-cartpole-và-rời-rạc-hóa).
- **Ghi chú rà soát nhỏ về [PHASE2_REPORT.md](PHASE2_REPORT.md):** Bảng bin sweep (§4.2) chỉ trình bày độ phủ & dung lượng (chưa ghép cột độ chính xác Top-1/return trực tiếp vào bảng và chưa ghi chú `MB/GB` thập phân), thiếu block 5W1H chính thức & SD giữa seed, và phụ lục PowerShell trỏ cứng `Python311`; log cá nhân của tác giả ([nhat.md](../../../docs/AI-Human-logs/nhat.md)) chưa được điền.

---

### 4.3. Phase 3 — Mục 4.4 đến hết Mục 5 (Dynamic Programming, Đánh giá & Bản chất thuật toán)

- **Trạng thái:** **ĐẠT 100% KỸ THUẬT, SỐ LIỆU & CÂU TRẢ LỜI · CHƯA TÁCH `PHASE3_REPORT.md` RIÊNG.**
- **Các nội dung đã hiện thực trong code ([dynamic_programming.py](../src/dynamic_programming.py), [run_lab1.py](../src/run_lab1.py)):**
  - **Mục 4.4 (Value Iteration & Policy Iteration):** `BellmanModel` xây dựng toán tử Bellman thưa chỉ trên các trạng thái và cạnh có mẫu (`np.bincount`); `solve_vi` lặp backup đồng bộ đến khi Bellman optimality residual $\le 10^{-5}$; `solve_pi` xen kẽ Policy Evaluation và Policy Improvement (giữ hành động cũ khi chênh lệch $\le 10^{-12}$ để tránh dao động). Cả hai được kiểm thử nhất quán trên MDP nhỏ trong [test_foundations.py](../tests/test_foundations.py#L16-L29) và kiểm thử ngắt/khôi phục checkpoint trong [test_pipeline.py](../tests/test_pipeline.py#L37-L71).
  - **Mục 4.5 (Đánh giá & so sánh DP vs Random):** Đánh giá Random, VI và PI trên **cùng tập 100 reset seeds** của `CartPole-v1` (mỗi seed trong `[42, 123, 2026]`), xuất đồ thị so sánh [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png) và đồ thị hội tụ [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png).
  - **Mục 5 (Phân tích bản chất thuật toán):** Phân tích đầy đủ nhu cầu mô hình, lý do ước lượng $\hat{P}$, bài toán `100,000` trạng thái (kèm bằng chứng thực nghiệm tại 18 bins = `104,976` trạng thái), hạn chế với không gian liên tục và ưu/nhược điểm lớn nhất của model-based DP.

> **5W1H — Phase 3 Dynamic Programming (VI vs PI) & Control Evaluation vs Random**
> - **What**: Chi phí lập kế hoạch (vòng lặp ngoài, policy evaluation sweeps, backups, thời gian chạy `wall_seconds`, tỷ lệ hội tụ) và hiệu năng điều khiển trên Gymnasium thực (`mean_reward`, `paired_gain`, `std_reward`, `p10_reward`, `max_reward`, `truncated_episodes`).
> - **Why**: So sánh VI vs PI (Mục 4.4), chứng minh mức cải thiện của DP so với Random Agent (Mục 4.5) và kiểm chứng khả năng mở rộng (Mục 5).
> - **When**: Đo ngày `2026-12-10T23:30:01+07:00`, 3 seeds `[42, 123, 2026]`, cấu hình tham chiếu `10` bins, `2,000` ep thu mẫu, $\gamma=0.99$, tolerance $10^{-5}$.
> - **Where**: [study_summary.json](../experiments/lab1_foundations/results/study_summary.json), [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png), [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png); chạy trên CPU Windows (Python `3.12.13`, Gymnasium `1.4.0`, PyTorch `2.15.0+cpu`).
> - **Who**: Nhóm Lab 1 (hỗ trợ Codex) — phục vụ đánh giá học phần.
> - **How**: VI và PI giải trên cùng `EmpiricalMDP` với cùng ngưỡng dừng; thời gian đo bằng `perf_counter` chỉ tính phần lập kế hoạch; đánh giá điều khiển dùng `100` episodes paired reset seeds trên `CartPole-v1`.

#### Bảng 4.3a — So sánh Value Iteration vs Policy Iteration (Mục 4.4, cấu hình tham chiếu 10 bins)

| Thuật toán | Hội tụ (33 runs) | Vòng lặp ngoài | Lượt Policy Evaluation | Tổng Backups | Thời gian (`perf_counter`) | Khớp hành động VI–PI | $\max \|V_{\text{VI}} - V_{\text{PI}}\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration (VI)** | `33 / 33` | `1,146.0 ± 0.0` | — | `417,508 ± 49,997` | **`20.10 ± 1.35 ms`** | `99.19 ± 1.39%` | `0.000995` |
| **Policy Iteration (PI)** | `33 / 33` | **`7.0 ± 1.0`** | `4,974.3 ± 452.4` | `914,473 ± 196,777` | `30.87 ± 2.49 ms` | `99.19 ± 1.39%` | `0.000995` |

*Kết luận Mục 4.4:* PI hội tụ sau **rất ít vòng lặp ngoài** (`7` vs `1,146`), nhưng trong cài đặt đánh giá policy lặp tuyến tính trên mô hình thưa này, PI tốn nhiều backups (`~2.19×`) và thời gian chạy hơn VI (`~1.54×`).

#### Bảng 4.3b — Đánh giá & so sánh Policy DP vs Random Agent trên `CartPole-v1` (Mục 4.5)

| Chiến lược | Mean Return ± SD giữa seed | Mức tăng ghép cặp (`paired_gain`) | SD giữa episode (TB) | Phân vị 10% (`p10`) | Max Return (TB) | Chạm TimeLimit 500 (`truncated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Agent** | `21.59 ± 0.97` | `0.00` *(mốc)* | `11.15` | `10.97` | `67.33` | `0.0 / 100` |
| **Value Iteration** | **`168.14 ± 3.41`** | **`+146.55 ± 4.37`** (`~7.79×`) | `66.47` | **`113.80`** | **`500.00`** | `2.0 / 100` |
| **Policy Iteration** | **`168.14 ± 3.41`** | **`+146.55 ± 4.37`** (`~7.79×`) | `66.47` | **`113.80`** | **`500.00`** | `2.0 / 100` |

- **Kiểm tra câu hỏi [QUESTION.md](QUESTION.md):** Đủ 2/2 câu so sánh Mục 4.4, đủ 3/3 tiêu chí đánh giá Mục 4.5 và đủ 5/5 câu hỏi bản chất thuật toán Mục 5 trong [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md#5-value-iteration-và-policy-iteration).
- **Thiếu sót so với Mục 6:** Chưa tách `PHASE3_REPORT.md` theo mạch câu chuyện thuyết trình; khi thuyết trình Mục 4.5 cần nhấn mạnh phân biệt giữa *hội tụ lập kế hoạch offline* (`dp_convergence.png`) và *đánh giá policy cố định online* (`cartpole_comparison.png`).

---

## 5. Từ điển chỉ số (5W1H Metric Description Pairs)

Theo quy chuẩn [RESULTS_REPORTING.md §3](../../../agents/rules/RESULTS_REPORTING.md#3-metric-description-pairs):

| Chỉ số | Mô tả 5W1H (What / How / Why) |
| :--- | :--- |
| `mean_reward` | **What**: Tổng reward chưa chiết khấu trung bình mỗi episode. **How**: Trung bình trên 100 episode đánh giá mỗi seed, rồi lấy trung bình ± SD mẫu qua 3 seeds. **Why**: Thước đo hiệu năng điều khiển chính. |
| `paired_gain` | **What**: Mức tăng return của DP so với Random trên cùng tập reset seed CartPole. **How**: $\frac{1}{N}\sum_i (R_{\text{DP}}^{(i)} - R_{\text{Random}}^{(i)})$. **Why**: Loại bỏ nhiễu trạng thái khởi tạo khi so sánh trực tiếp. |
| `p10_reward` / `std_reward` | **What**: Phân vị 10% (sàn hiệu năng ở các lượt kém) và độ lệch chuẩn giữa các episode. **How**: Tính theo từng seed rồi lấy trung bình qua 3 seeds. **Why**: Đánh giá độ ổn định và độ tin cậy của policy. |
| `pair_coverage` | **What**: Tỷ lệ cặp $(s,a)$ từng xuất hiện trên toàn lưới rời rạc. **How**: `observed_pairs / (2 * bins^4)`. **Why**: Đo mức độ thưa của lưới khi tăng độ phân giải (curse of dimensionality). |
| `held_out_pair_coverage` | **What**: Tỷ lệ transitions trong 100 ep held-out có cặp $(s,a)$ đã xuất hiện trong tập thu mẫu. **How**: `covered_transitions / held_out_transitions`. **Why**: Đo mức độ đầy đủ của dữ liệu trên phân phối thực tế. |
| `held_out_next_state_top1_accuracy` | **What**: Tỷ lệ dự đoán đúng bin trạng thái kế tiếp phổ biến nhất (mode) trên phần held-out được phủ. **How**: So sánh `argmax_{s'} P(s'|s,a)` với bin thực tế. **Why**: Đo độ sắc nét của mô hình chuyển trạng thái. |
| `held_out_transition_brier_score` | **What**: Sai số toàn phương phân phối xác suất chuyển trạng thái trên phần held-out được phủ. **How**: Trung bình $\sum_{s'}(\hat{P}(s'\mid s,a) - \mathbf{1}[s'=s'_{\text{thật}}])^2$ (càng nhỏ càng tốt). **Why**: Đo độ hiệu chỉnh xác suất toàn phân phối chứ không chỉ mode. |
| `held_out_reward_mean_absolute_error` | **What**: Sai số tuyệt đối trung bình giữa $\hat{R}(s,a)$ và reward thực tế. **How**: Trung bình $|\hat{R}(s,a) - r|$ trên phần được phủ. **Why**: Xác minh độ chính xác ước lượng hàm thưởng. |
| `iterations` / `evaluation_sweeps` / `backups` | **What**: Số vòng lặp ngoài, số lượt quét đánh giá policy (chỉ PI) và tổng số cập nhật cặp $(s,a)$. **How**: Đếm trực tiếp trong `solve_vi` / `solve_pi`. **Why**: So sánh tốc độ hội tụ và khối lượng tính toán độc lập với phần cứng. |
| `wall_seconds` | **What**: Thời gian thực thi lập kế hoạch trên CPU. **How**: `time.perf_counter()` từ khi dựng `BellmanModel` tới khi xuất policy. **Why**: Đo chi phí thời gian thực tế của VI vs PI. |

---

## 6. Tồn đọng, Rủi ro & Hành động đề xuất trước khi nộp

| # | Hạng mục tồn đọng / Lệch trạng thái | Mức độ | Phạm vi | Hành động đề xuất |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Chưa tách báo cáo thuyết trình riêng cho Phase 3** | Trung bình | Phase 3 | Tạo `PHASE3_REPORT.md` theo khung câu chuyện ngắn gọn giống [PHASE1_REPORT.md](PHASE1_REPORT.md) và [PHASE2_REPORT.md](PHASE2_REPORT.md) (trích số từ [study_summary.json](../experiments/lab1_foundations/results/study_summary.json) & [ANALYSIS_ANSWERS.md](ANALYSIS_ANSWERS.md)) để đồng bộ 3 phase. |
| 2 | **Nhật ký AI–Human chưa điền đóng góp cá nhân (gồm tác giả Phase 2)** | Trung bình | Quản trị nhóm | Điền log thực tế cho [nhat.md](../../../docs/AI-Human-logs/nhat.md) (tác giả commit `a311350`), cập nhật đóng góp cá nhân trong [thanh.md](../../../docs/AI-Human-logs/thanh.md), [huy.md](../../../docs/AI-Human-logs/huy.md) và bảng phân công tại [AI-Human-logs/README.md](../../../docs/AI-Human-logs/README.md). |
| 3 | **Góp ý nhỏ về 5W1H & bảng trong `PHASE2_REPORT.md`** | Nhỏ | Phase 2 | Tùy chọn bổ sung cột Top-1/return + ghi chú `MB/GB` thập phân ở bảng §4.2, SD giữa 3 seed và block 5W1H đầy đủ theo [RESULTS_REPORTING.md](../../../agents/rules/RESULTS_REPORTING.md); thống nhất đường dẫn Python trong phụ lục với `.venv`. |
| 4 | **`LAB1_STATUS.md` chưa liên kết tới `PHASE2_REPORT.md` và `01_LAB1_FOUNDATIONS.md` còn `[STATUS: ACTIVE]`** | Nhỏ | Docs Lab 1 | Bổ sung link [PHASE2_REPORT.md](PHASE2_REPORT.md) & [nhat.md](../../../docs/AI-Human-logs/nhat.md) vào [LAB1_STATUS.md](progress/LAB1_STATUS.md); đổi `[STATUS: ACTIVE]` → `[STATUS: COMPLETED]` trong [01_LAB1_FOUNDATIONS.md](phases/01_LAB1_FOUNDATIONS.md#L13). |
| 5 | **Lệch bộ seed giữa Phase 1 độc lập và Study tổng hợp** | Nhỏ | Phase 1 ↔ 3 | `PHASE1_REPORT.md` dùng seeds `42, 1042, 2042` (`CartPole = 22.57`), còn `ANALYSIS_ANSWERS.md` dùng seeds `42, 123, 2026` (`CartPole = 21.59 ± 0.97`). Ghi chú rõ khi chuyển mạch thuyết trình từ Phase 1 sang Phase 3. |
| 6 | **Thiếu `experiments/random_baseline/results/README.md` & liên kết hỏng trong `docs/DESIGN.md`** | Nhỏ | Phase 1 & Repo | Bổ sung file chỉ mục 5W1H cho `random_baseline/results/`; sửa `../../labs/...` → `../labs/...` ở [DESIGN.md](../../../docs/DESIGN.md#L107-L109) cho Lab 2–4. |
| 7 | **Chưa tạo `.venv` Python 3.12 trên máy hiện tại & chưa có file `runs/` cục bộ** | Trung bình | Môi trường local | Máy hiện tại có `python 3.13.14` (ngoài phạm vi `>=3.11, <3.13` của [pyproject.toml](../../../pyproject.toml#L10)). Cần tạo `.venv` Python 3.12 trước khi chạy lại `pytest`, `ruff` hoặc tái tạo file `.pt`/`.npz` demo. |

---

## 7. Lệnh tái lập & Kiểm chứng

Chạy từ thư mục gốc repository (`Reinforcement_Learning_Course`) trong môi trường Python `3.11` hoặc `3.12` (tham khảo [SETUP.md](../../../SETUP.md) và [README.md](../README.md#6-implementation--reproduction)):

```powershell
# 1. Tái lập Phase 1 (khảo sát môi trường + Random Agent 3 seeds)
python -m labs.lab1_rl_foundations.src.env_inspection
python -m labs.lab1_rl_foundations.src.run_random --env both --episodes 100 --seeds 42 1042 2042

# 2. Tái lập 1 lượt chạy chuẩn đầy đủ Phase 1-3 (sinh empirical_mdp.npz, checkpoints .pt, plots)
python -m labs.lab1_rl_foundations.src.run_lab1

# 3. Tái lập toàn bộ 33 lượt chạy study (bin sweep + sample budget sweep + CSV/JSON/PNG)
python -m labs.lab1_rl_foundations.src.run_study

# 4. Kiểm thử tự động & kiểm tra chất lượng mã nguồn
python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu"
ruff check src labs tests
python -m pip check
```
