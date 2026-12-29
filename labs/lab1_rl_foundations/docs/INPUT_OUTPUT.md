# Lab 1 — Bản Đồ Input → Output, Trạng Thái 3 Phase & Chỉ Mục Artifact (`INPUT_OUTPUT.md`)

- **Motivation/Background**: Đề bài Lab 1 được chia thành 3 phase theo [REQUIREMENT.md](REQUIREMENT.md#6-phân-chia-3-phase) để phân công nhóm, yêu cầu mỗi giai đoạn đều có báo cáo chuẩn hóa, mã thực thi tự tái lập, bằng chứng định lượng 5W1H và rà soát audit minh bạch.
- **Purpose**: Rà soát trung thực trạng thái hoàn thành của cả 3 phase so với [REQUIREMENT.md](REQUIREMENT.md) sau khi hoàn thiện đầy đủ Phase 1 (kèm HUD demos & video), Phase 2 (không DP/VI), Phase 3 CSR Dynamic Programming ([PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [QUESTIONS.md](QUESTIONS.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb)) song song với bộ Study 3-seed, đồng thời lập chỉ mục báo cáo, danh mục artifact và bản đồ Input → Xử lý → Output cho toàn bộ `lab1_rl_foundations`.
- **Overview Pipeline**: Chuẩn hóa Phase 1 (`200` ep, `seed=42`, `window=20`, HUD demos + video) qua [phase1_random_baseline.py](../legacy/phase1_random_baseline.py) và Phase 2 (`500,000` uniform samples, 6 mức `NB` × 5 mức `N`, không DP/VI) qua [run_phase2_audit.py](../legacy/run_phase2_audit.py) → chạy Phase 3 CSR DP (`VI`, `PI-iter`, `PI-spsolve` qua `3` subprocess/phương pháp trên `NB ∈ {10, 14}`) qua [run_phase3_dp.py](../legacy/run_phase3_dp.py) song song với pipeline Study 3-seed → kiểm thử `pytest` toàn bộ repo → xuất báo cáo Markdown, HTML độc lập và walkthrough Notebook.
- **Detailed Plan**: §1 Tổng quan trạng thái 3 Phase; §2 Chỉ mục Báo cáo (Report Index); §3 Bản đồ Input → Xử lý → Output & Chỉ mục Artifact; §4 Rà soát chi tiết từng Phase (Phase 1, Phase 2, Phase 3 CSR DP & 3-Seed Study); §5 Từ điển chỉ số (5W1H); §6 Tồn đọng & Hành động đề xuất trước khi nộp; §7 Lệnh tái lập & kiểm chứng.
- **References**: [REQUIREMENT.md](REQUIREMENT.md), [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml), [FINAL_REPORT.md](reports/FINAL_REPORT.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [LAB1_KNOWLEDGE.md](LAB1_KNOWLEDGE.md), [QUESTIONS.md](QUESTIONS.md), [Lab1.pdf](../../../docs/assignments/Lab1.pdf), [AUDIT_LAB1_PHASE1_PHASE2.md](../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md), [config_lab1.yaml](../configs/config_lab1.yaml), [DEFINE.md](../../../docs/DEFINE.md), [DESIGN.md](../../../docs/DESIGN.md), [01_LAB1_FOUNDATIONS.md](phases/01_LAB1_FOUNDATIONS.md), [LAB1_STATUS.md](progress/LAB1_STATUS.md), [PHASE1_REPORT.md](phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](phases/PHASE2_REPORT.md), [PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md), [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb), [RESULTS_REPORTING.md](../../../agents/rules/RESULTS_REPORTING.md), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-14T13:55:00+07:00
- **Last Updated**: 2026-12-27T22:39:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Tổng quan trạng thái 3 Phase](#1-tổng-quan-trạng-thái-3-phase)
- [2. Chỉ mục Báo cáo (Report Index)](#2-chỉ-mục-báo-cáo-report-index)
- [3. Bản đồ Input → Xử lý → Output & Chỉ mục Artifact](#3-bản-đồ-input--xử-lý--output--chỉ-mục-artifact)
  - [3.1. Ma trận Input / Script / Output theo từng Phase](#31-ma-trận-input--script--output-theo-từng-phase)
  - [3.2. Chỉ mục Artifact đã lưu trên Git (Committed)](#32-chỉ-mục-artifact-đã-lưu-trên-git-committed)
  - [3.3. Artifact Runtime & Binary (Sinh khi chạy local, bị `.gitignore`)](#33-artifact-runtime--binary-sinh-khi-chạy-local-bị-gitignore)
- [4. Rà soát chi tiết từng Phase](#4-rà-soát-chi-tiết-từng-phase)
  - [4.1. Phase 1 — Mục 1 đến Mục 3 (Cài đặt, Khảo sát môi trường, Random Agent)](#41-phase-1--mục-1-đến-mục-3-cài-đặt-khảo-sát-môi-trường-random-agent)
  - [4.2. Phase 2 — Mục 4.1 đến Mục 4.3 (MDP, Rời rạc hóa, Ước lượng Model-Based MDP)](#42-phase-2--mục-41-đến-mục-43-mdp-rời-rạc-hóa-ước-lượng-model-based-mdp)
  - [4.3. Phase 3 — Mục 4.4 đến hết Mục 5 (Dynamic Programming, Đánh giá & Bản chất thuật toán)](#43-phase-3--mục-44-đến-hết-mục-5-dynamic-programming-đánh-giá--bản-chất-thuật-toán)
- [5. Từ điển chỉ số (5W1H Metric Description Pairs)](#5-từ-điển-chỉ-số-5w1h-metric-description-pairs)
- [6. Tồn đọng, Rủi ro & Hành động đề xuất trước khi nộp](#6-tồn-đọng-rủi-ro--hành-động-đề-xuất-trước-khi-nộp)
- [7. Lệnh tái lập & Kiểm chứng](#7-lệnh-tái-lập--kiểm-chứng)

---

## 1. Tổng quan trạng thái 3 Phase

Theo phân công tại [REQUIREMENT.md §6](REQUIREMENT.md#6-phân-chia-3-phase), trạng thái hiện tại của toàn bộ Lab 1:

| Phase | Phạm vi theo [REQUIREMENT.md](REQUIREMENT.md) | Code & Test | Số liệu & Biểu đồ | Trả lời câu hỏi | Báo cáo riêng | Trạng thái tổng thể |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Phase 1** | Mục 1–3: Cài đặt thư viện, khảo sát `CartPole-v1` & `MountainCar-v0`, HUD demos & video, Random Agent (`≥ 100` ep) | Hoàn tất ([phase1_random_baseline.py](../legacy/phase1_random_baseline.py), [env_inspection.py](../legacy/env_inspection.py), [demo_cartpole_hud.py](../legacy/demo_cartpole_hud.py), [demo_mountaincar_hud.py](../legacy/demo_mountaincar_hud.py), [test_phase2_audit.py](../tests/test_phase2_audit.py)) | Đầy đủ (`200` ep/env, `seed=42`, `window=20`: CartPole `23.77 ± 14.05`, MountainCar `-200.00 ± 0.00` + 2 PNG learning curves + 2 HUD PNGs + 3 MP4 videos) | Đủ 9/9 câu | Đã có ([PHASE1_REPORT.md](phases/PHASE1_REPORT.md)) | **HOÀN THÀNH ĐẦY ĐỦ** |
| **Phase 2** | Mục 4.1–4.3: Mô hình hóa MDP, State Discretization + bảng chỉ số trạng thái, Model-Based MDP từ Samples (**không DP/VI**) | Hoàn tất ([model_audit.py](../legacy/model_audit.py), [audit_plots.py](../legacy/audit_plots.py), [run_phase2_audit.py](../legacy/run_phase2_audit.py), [test_phase2_audit.py](../tests/test_phase2_audit.py)) | Đầy đủ (`500,000` uniform samples, SHA-256 `ba5e0a7e...`, 6 mức `NB` × 5 mức `N`, 10k rollout thuần trong $\hat{P}$ vs 10k thật + 2 PNG) | Đủ 6/6 câu + định nghĩa Sample | Đã có ([PHASE2_REPORT.md](phases/PHASE2_REPORT.md)) | **HOÀN THÀNH ĐẦY ĐỦ** |
| **Phase 3** | Mục 4.4–4.5 & Mục 5: Value Iteration, Policy Iteration (`PI-iter`, `PI-spsolve`), so sánh DP vs Random, bản chất DP | Hoàn tất cả **CSR Phase 3 DP** ([phase3_dp_core.py](../legacy/phase3_dp_core.py), [phase3_dp_plots.py](../legacy/phase3_dp_plots.py), [run_phase3_dp.py](../legacy/run_phase3_dp.py), [test_phase3_dp.py](../tests/test_phase3_dp.py)) và **3-Seed Study** ([dynamic_programming.py](../legacy/dynamic_programming.py), [run_lab1.py](../legacy/run_lab1.py), [run_study.py](../legacy/run_study.py), [test_pipeline.py](../tests/test_pipeline.py)) | Đầy đủ: **CSR DP** (`NB=10`: `329.23 ± 114.11` vs Random `22.26 ± 11.92`, VI `0.905s`, PI-spsolve `227.3→516.5 MB`, 10 PNGs) & **3-Seed Study** (`33/33` runs, VI/PI `178.13 ± 9.98` vs Random `23.17 ± 1.63`, 4 PNGs) | Đủ 5/5 câu + 3 tiêu chí + 12 Q&A ([PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [QUESTIONS.md](QUESTIONS.md), [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md)) | Đã có ([PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb)) | **HOÀN THÀNH ĐẦY ĐỦ** |

> [!NOTE]
> **Hai bộ thực nghiệm Phase 3 bổ trợ nhau sạch sẽ:**
> - **Phase 3 CSR DP (Huy — `experiments/phase3_dp/`):** Nạp read-only trực tiếp ma trận thưa CSR của Phase 2 (`NB ∈ {10, 14}`, `500k` uniform samples trên `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]`, `TERM = NB^4`), đối chiếu `VI` vs `PI-iter` vs `PI-spsolve` qua `3` subprocess đo OS Peak RSS thật (`psutil`), báo cáo chi tiết tại [PHASE3_REPORT.md](phases/PHASE3_REPORT.md) và [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html).
> - **Phase 3 Study 3-seed (nhóm — `experiments/lab1_foundations/`):** Giữ nguyên vẹn pipeline trong [config_lab1.yaml](../configs/config_lab1.yaml) (`seeds: [42, 10042, 20042]`, biên Gymnasium default `±4.8 / ±0.41888 / ±4.0`, thu mẫu rollout Random cho VI/PI), báo cáo tại [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md). Toàn bộ unit & smoke tests kiểm chứng đồng thời cả hai pipeline đều pass sạch.

---

## 2. Chỉ mục Báo cáo (Report Index)

| # | Tài liệu | Loại | Phạm vi / Nội dung chính | Trạng thái hiện tại |
| :-: | :--- | :--- | :--- | :--- |
| 1 | [REQUIREMENT.md](REQUIREMENT.md) | Đề bài & Phân công | Yêu cầu chi tiết Mục 1–5 của Lab 1 và quy ước chia 3-phase ở Mục 6 | Hoàn thiện |
| 2 | [Lab1.pdf](../../../docs/assignments/Lab1.pdf) | Đề gốc (PDF) | Bản lưu nguyên văn đề thực hành Lab 1 của giảng viên | Lưu trữ gốc |
| 3 | [README.md](../README.md) | Hướng dẫn Lab 1 | Mục tiêu, môi trường, bài tập, sơ đồ module và lệnh tái lập cho cả 3 phase | Đã đồng bộ (`2026-12-21`) |
| 4 | [01_LAB1_FOUNDATIONS.md](phases/01_LAB1_FOUNDATIONS.md) | Đặc tả thiết kế | Đặc tả thiết kế Lab 1 & giao thức Study 3-seed | `[STATUS: COMPLETED]` |
| 5 | [LAB1_STATUS.md](progress/LAB1_STATUS.md) | Theo dõi tiến độ | Ma trận bằng chứng nghiệm thu và kết quả `pytest` | `[STATUS: COMPLETED]` |
| 6 | [PHASE1_REPORT.md](phases/PHASE1_REPORT.md) | Báo cáo Phase 1 | Mục 1–3 chuẩn hóa: khảo sát môi trường, HUD demos & video, Random Agent `200` ep (`seed=42`, `window=20`), 5W1H, 2 biểu đồ & vấn đáp | `[STATUS: COMPLETED]` (`2026-12-21`) |
| 7 | [PHASE2_REPORT.md](phases/PHASE2_REPORT.md) | Báo cáo Phase 2 | Mục 4.1–4.3 chuẩn hóa (không DP/VI): MDP, rời rạc hóa + bảng chỉ số `0..9999 + TERM`, `500k` uniform samples, CSR lookup `nb_10`, Q1 Coverage vs $\lambda$ & Q2 Model vs Real | `[STATUS: COMPLETED]` (`2026-12-21`) |
| 8 | [PHASE3_REPORT.md](phases/PHASE3_REPORT.md) | Báo cáo Phase 3 (CSR DP) | Mục 4.4–4.5 & Mục 5 trên mô hình CSR Phase 2 (`NB ∈ {10, 14}`): Toy gate, State `5595`, `VI` vs `PI-iter` vs `PI-spsolve` (OS Peak RSS), Eval thật `329.23` vs Random `22.26`, 10 biểu đồ PNG | `[STATUS: COMPLETED]` (`2026-12-21`) |
| 9 | [QUESTIONS.md](QUESTIONS.md) | Tổng hợp Q&A Vấn đáp | 12 câu hỏi thực hành & phản biện giảng viên bám sát số liệu Lab 1 | `[STATUS: ACTIVE]` (`2026-12-21`) |
| 10 | [FINAL_REPORT.md](reports/FINAL_REPORT.md) & [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html) | Báo cáo tổng hợp & Slide thuyết trình | Bản Markdown và Slide 14 trang (`←/→`, `G1/G2`) đồng bộ mạch `4.1 Bins → 4.2 Samples → 4.3 MDP → 4.4 DP & Đánh giá` (kèm 3 infographic `DP_FLOW`, `MDP_result`, `DP_OUTPUT` + 8 `Demo:` video links, 0 lỗi LaTeX) | `[STATUS: COMPLETED]` (`2026-12-27`) |
| 11 | [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb) & [02_lab1_basic_concepts.ipynb](../notebooks/02_lab1_basic_concepts.ipynb) | 2 Bản Notebook | Bản `01` hoàn chỉnh chuẩn gắn config YAML, script, HUD, 6 video & biểu đồ Phase 1–3; bản `02` code Python cơ bản tối giản tự chạy từng bước để học hiểu (kiểu `basic_gym_pipeline.py`) | `[STATUS: COMPLETED]` (`2026-12-22`) |
| 12 | [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md) | Báo cáo Study & Phase 3 | Trả lời đầy đủ toàn bộ câu hỏi Mục 1–5 kèm bảng 5W1H từ bộ Study 33 runs 3-seed (VI/PI vs Random) | Giữ nguyên vẹn cho Study 3-seed |
| 13 | [AUDIT_LAB1_PHASE1_PHASE2.md](../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md) | Báo cáo Audit chính thức | Kiểm định mã nguồn, SHA-256, dependency, Archetype B & ma trận tuân thủ `agents/rules/*` | `[STATUS: ACTIVE]` (`2026-12-15`) |
| 14 | [random_baseline/results/README.md](../experiments/random_baseline/results/README.md) | Chỉ mục kết quả Phase 1 | Mô tả 5W1H cho `phase1_summary.json`, 2 biểu đồ Random, 2 HUD PNGs & 5 demo MP4 | Đã đồng bộ (`2026-12-21`) |
| 15 | [phase2_model_audit/results/README.md](../experiments/phase2_model_audit/results/README.md) | Chỉ mục kết quả Phase 2 | Mô tả 5W1H cho `summary.csv`, `coverage_grid.csv`, `.meta.json`, `.sha256`, `nb_*/metrics.json` và 2 biểu đồ Q1/Q2 | Hoàn tất (`2026-12-15`) |
| 16 | [phase3_dp/results/README.md](../experiments/phase3_dp/results/README.md) | Chỉ mục kết quả Phase 3 CSR | Mô tả 5W1H cho `toy_mdp_summary.json`, `summary.json`, `nb_{10,14}` CSV/JSON/PNG & `dp_solution.npz` | Mới bổ sung (`2026-12-21`) |
| 17 | [lab1_foundations/results/README.md](../experiments/lab1_foundations/results/README.md) | Chỉ mục kết quả Phase 3 Study | Mô tả 5W1H giao thức Study 33 runs, bảng chỉ mục CSV/JSON/PNG cho VI/PI | Giữ nguyên vẹn |
| 18 | [INPUT_OUTPUT.md](INPUT_OUTPUT.md) | Bản đồ Input → Output | Tài liệu này: ánh xạ Input → Xử lý → Output, chỉ mục report, danh mục artifact và trạng thái 3 phase | `[STATUS: ACTIVE]` |
| 19 | [huy.md](../../../docs/AI-Human-logs/huy.md) | Nhật ký AI–Human | Đã ghi đầy đủ quá trình làm việc & đồng bộ toàn bộ Lab 1 | Đã cập nhật (`2026-12-21`) |
| 20 | [thanh.md](../../../docs/AI-Human-logs/thanh.md), [nhat.md](../../../docs/AI-Human-logs/nhat.md) | Nhật ký AI–Human | `thanh.md` đã ghi 2 phiên Codex; `nhat.md` đang là mẫu trống | Chờ thành viên bổ sung |
| 21 | [LAB1_KNOWLEDGE.md](LAB1_KNOWLEDGE.md) | Kiến thức tối thiểu Lab 1 | Tài liệu độc lập cô đọng kiến thức nền tối thiểu để hiểu cả 3 phase của Lab 1 | `[STATUS: ACTIVE]` (`2026-12-21`) |
| 22 | [RL_QA_NOTES.md](RL_QA_NOTES.md) | Ghi chú Hỏi–Đáp RL, MDP & DP | Tổng hợp gọn 8 câu hỏi–đáp cốt lõi (phiên `2026-12-17` & `2026-12-21`: PE/PI, 2 cách giải PI, `vòng ngoài` vs `sweep`, log scale, 5 biểu đồ 4.4–4.5, `eps`, tối ưu `(x, v)`) | `[STATUS: ACTIVE]` (`2026-12-21`) |
| 23 | [questions/README.md](questions/README.md) | Ngân hàng câu hỏi 3 Phase | Phân công độc lập `PHASE{1,2,3}_QUESTIONS.md` theo chuẩn 70/30 + highlight & chấm Rate dễ bị cô hỏi | `[STATUS: ACTIVE]` (`2026-12-21`) |
| 24 | [infographic/DP_FLOW/CONTENT.md](infographic/DP_FLOW/CONTENT.md) | Infographic & lời thuyết trình | Ảnh tổng quan 4 chặng [mdp_dp_pipeline.png](infographic/DP_FLOW/mdp_dp_pipeline.png) kèm kịch bản thuyết trình ~45s & bảng Input → Output | `[STATUS: ACTIVE]` (`2026-12-21`) |
| 25 | [SCRIPT_DATA_FLOW.md](SCRIPT_DATA_FLOW.md) | Sổ soi biến luồng code (`src/`) | Trace kiểu Debugger Watch (`IN → VARS → OUT` + `Used by`) với giá trị & shape thật qua đủ 7 file trong `src/` (`bins=10`, `500k` mẫu, `seed=42`, ô `5595`) | `[STATUS: ACTIVE]` (`2026-12-23`) |
| 26 | [infographic/SCRIPT_DATA_FLOW/CONTENT.md](infographic/SCRIPT_DATA_FLOW/CONTENT.md) | Prompt & kịch bản Infographic luồng biến | Quy hoạch 3 ảnh 16:9 đồng bộ Style Lock + 3 Prompt tối giản chữ cho AI tạo ảnh ngoài + lời thuyết trình ~15s/ảnh | `[STATUS: ACTIVE]` (`2026-12-23`) |
| 27 | [infographic/MDP_result/CONTENT.md](infographic/MDP_result/CONTENT.md) | Infographic cấu trúc MDP (`P` 3D · `R` 2D · `CSR`) | Ảnh [img.png](infographic/MDP_result/img.png) minh họa khối 3D `|A|×10,001²`, bảng 2D `10,001×|A|` & nén thưa CSR `< 1 MB` (đã nhúng vào Mục 4.3 của Slide/HTML/MD/Notebook) | `[STATUS: ACTIVE]` (`2026-12-27`) |
| 28 | [infographic/DP_OUTPUT/CONTENT.md](infographic/DP_OUTPUT/CONTENT.md) | Infographic 3 bảng đầu ra DP (`V* → Q* → π*`) | Ảnh [img.png](infographic/DP_OUTPUT/img.png) minh họa dây chuyền `V* (1D) → R+γPV → Q* (2D) → argmax → π* (1D)` qua ô `5595` (đã nhúng vào Mục 4.4 của Slide/HTML/MD/Notebook) | `[STATUS: ACTIVE]` (`2026-12-27`) |
| 29 | [infographic/SAMPLE_OUTPUT/CONTENT.md](infographic/SAMPLE_OUTPUT/CONTENT.md) | Infographic bảng 500K Samples (`RAW → DISCRETE`) | Ảnh [img.png](infographic/SAMPLE_OUTPUT/img.png) minh họa `500,000 × 11` → `encode (10 bins)` → `500,000 × 4` với `done=True → 10000 TERM` (đã nhúng vào Mục 4.2 của Slide) | `[STATUS: ACTIVE]` (`2026-12-27`) |

---

## 3. Bản đồ Input → Xử lý → Output & Chỉ mục Artifact

### 3.1. Ma trận Input / Script / Output theo từng Phase

| Phase | Input (File & Nguồn đầu vào) | Module / Script xử lý | Output Committed (theo dõi trong Git) | Output Runtime / Binary (bị `.gitignore`) |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1**<br>(Mục 1–3) | • [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml) (`--env both --episodes 200 --seed 42 --window 20`)<br>• [base.txt](../../../requirements/base.txt), [pyproject.toml](../../../pyproject.toml)<br>• Gymnasium envs: `CartPole-v1`, `MountainCar-v0` | • [env_inspection.py](../legacy/env_inspection.py)<br>• [phase1_random_baseline.py](../legacy/phase1_random_baseline.py)<br>• [demo_cartpole_hud.py](../legacy/demo_cartpole_hud.py), [demo_mountaincar_hud.py](../legacy/demo_mountaincar_hud.py)<br>• [demo_cartpole_hud_config_terminate.py](../legacy/demo/demo_cartpole_hud_config_terminate.py), [demo_mountain_car_hud_config_terminate.py](../legacy/demo/demo_mountain_car_hud_config_terminate.py)<br>• [run_logger.py](../../../src/utils/run_logger.py) | • [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json)<br>• [random_baseline/results/README.md](../experiments/random_baseline/results/README.md)<br>• [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png)<br>• [cartpole_hud_demo.png](../experiments/random_baseline/plots/cartpole_hud_demo.png), [mountaincar_hud_demo.png](../experiments/random_baseline/plots/mountaincar_hud_demo.png)<br>• Demo videos: [cart_poly_no_truncate.mp4](../experiments/random_baseline/media/cart_poly_no_truncate.mp4), [cart_poly_truncate.mp4](../experiments/random_baseline/media/cart_poly_truncate.mp4), [cartpole_config_terminate.mp4](../experiments/random_baseline/media/cartpole_config_terminate.mp4), [mountain_car_truncate.mp4](../experiments/random_baseline/media/mountain_car_truncate.mp4), [mountain_car_config_terminate.mp4](../experiments/random_baseline/media/mountain_car_config_terminate.mp4)<br>• [PHASE1_REPORT.md](phases/PHASE1_REPORT.md) | Trong `experiments/random_baseline/runs/<ts>_phase1_random_200ep_seed42_*/`:<br>• `logs/*.log`<br>• `metrics/*_config.json`, `*_history.jsonl`, `summary.json`<br>• `plots/*.png` |
| **Phase 2**<br>(Mục 4.1–4.3,<br>không DP/VI) | • [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml) (`--sampling uniform --seed 42 --n-samples 500000 --bins 4 6 8 10 14 18 --n-grid 10k..500k`)<br>• `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]`<br>• Gymnasium env: `CartPole-v1` (baseline 10k ep) | • [model_audit.py](../legacy/model_audit.py)<br>• [audit_plots.py](../legacy/audit_plots.py)<br>• [run_phase2_audit.py](../legacy/run_phase2_audit.py)<br>• [run_logger.py](../../../src/utils/run_logger.py) | • [PHASE2_REPORT.md](phases/PHASE2_REPORT.md)<br>• [phase2_model_audit/results/README.md](../experiments/phase2_model_audit/results/README.md)<br>• [summary.csv](../experiments/phase2_model_audit/results/summary.csv)<br>• [coverage_grid.csv](../experiments/phase2_model_audit/results/coverage_grid.csv)<br>• [cartpole_500k.meta.json](../experiments/phase2_model_audit/results/cartpole_500k.meta.json) & [cartpole_500k.sha256](../experiments/phase2_model_audit/results/cartpole_500k.sha256)<br>• `nb_{4,6,8,10,14,18}/metrics.json`<br>• [q1_coverage_vs_lambda.png](../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png) & [q2_model_vs_real_dist.png](../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png) | Bị chặn tự động bởi `.gitignore:37` & `runs/`:<br>• `results/cartpole_500k.npz` (`~14.4 MB`)<br>• `results/nb_*/{counts_a0,counts_a1,n_sa}.npz`<br>• `runs/<ts>_phase2_audit_uniform_seed42_*/` |
| **Phase 3 (CSR DP)**<br>(Mục 4.4–5,<br>trên Phase 2 CSR) | • [config_lab1_csr.yaml](../configs/config_lab1_csr.yaml) (`γ=0.99`, `ε=1e-6`, `ε_eval=1e-7`, `runs=3`, `seed=42`)<br>• Read-only Phase 2 CSR `nb_{10,14}/{counts_a0,counts_a1,n_sa}.npz`, `metrics.json`<br>• Gymnasium env: `CartPole-v1` (`100` ep eval vs `10k` Random) | • [phase3_dp_core.py](../legacy/phase3_dp_core.py)<br>• [phase3_dp_plots.py](../legacy/phase3_dp_plots.py)<br>• [run_phase3_dp.py](../legacy/run_phase3_dp.py)<br>• [demo_cartpole_dp_inference.py](../legacy/demo/demo_cartpole_dp_inference.py)<br>• [run_logger.py](../../../src/utils/run_logger.py) | • [PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [QUESTIONS.md](QUESTIONS.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html)<br>• [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb)<br>• [phase3_dp/results/README.md](../experiments/phase3_dp/results/README.md)<br>• [toy_mdp_summary.json](../experiments/phase3_dp/results/toy_mdp_summary.json), [summary.json](../experiments/phase3_dp/results/summary.json)<br>• `nb_{10,14}/{metrics.json, convergence.csv, eval_vs_random.csv}`<br>• `10` biểu đồ PNG tại `experiments/phase3_dp/plots/nb_{10,14}/`<br>• Video inference: [inference_3_algorithms.mp4](../experiments/phase3_dp/media/inference_3_algorithms.mp4), [win_at_500step.mp4](../experiments/phase3_dp/media/win_at_500step.mp4), [over_500step_no_truncate.mp4](../experiments/phase3_dp/media/over_500step_no_truncate.mp4) | Bị chặn tự động bởi `.gitignore` & `runs/`:<br>• `results/nb_{10,14}/dp_solution.npz`<br>• `runs/<ts>_phase3_dp_seed42_*/` |
| **Phase 3 (Study)**<br>(Mục 4.4–5,<br>3-seed Study) | • [config_lab1.yaml](../configs/config_lab1.yaml) (`seeds: [42, 10042, 20042]`, `gamma: 0.99`, `tolerance: 1e-5`, biên Gym default `±4.8 / ±0.41888 / ±4.0`)<br>• Gymnasium envs: `CartPole-v1`, `MountainCar-v0` | • [config.py](../legacy/config.py)<br>• [discretized_mdp.py](../legacy/discretized_mdp.py)<br>• [dynamic_programming.py](../legacy/dynamic_programming.py)<br>• [random_agent.py](../legacy/random_agent.py)<br>• [reporting.py](../legacy/reporting.py)<br>• [run_lab1.py](../legacy/run_lab1.py), [run_study.py](../legacy/run_study.py) | • [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [study_summary.json](../experiments/lab1_foundations/results/study_summary.json)<br>• [discrete_state_space_table.csv](../experiments/lab1_foundations/results/discrete_state_space_table.csv)<br>• [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png), [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png), [bin_sweep.png](../experiments/lab1_foundations/plots/bin_sweep.png), [sample_budget_sweep.png](../experiments/lab1_foundations/plots/sample_budget_sweep.png)<br>• [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md) | Trong `experiments/lab1_foundations/runs/`:<br>• `checkpoints/*_{best,last}.pt`<br>• `metrics/empirical_mdp.npz`, `dp_trace.json`, `summary.json`<br>• `logs/*.log` |
| **Kiểm thử & Audit** | • [pytest.ini](../../../pytest.ini), [pyproject.toml](../../../pyproject.toml), [conftest.py](../../../tests/conftest.py) | • [test_smoke.py](../../../tests/test_smoke.py)<br>• [test_foundations.py](../tests/test_foundations.py)<br>• [test_demo_configs.py](../tests/test_demo_configs.py)<br>• [test_phase2_audit.py](../tests/test_phase2_audit.py)<br>• [test_phase3_dp.py](../tests/test_phase3_dp.py)<br>• [test_pipeline.py](../tests/test_pipeline.py) | • [AUDIT_LAB1_PHASE1_PHASE2.md](../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md)<br>• Toàn bộ unit, smoke & artifact-integrity tests PASS | Tệp tạm trong `tmp_path` khi chạy `pytest` |

### 3.2. Chỉ mục Artifact đã lưu trên Git (Committed)

| Nhóm | Đường dẫn Artifact | Phase phục vụ | Vai trò / Nội dung chính |
| :--- | :--- | :---: | :--- |
| **Dữ liệu Phase 1** | [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json) | Phase 1 | Spec 2 môi trường và thống kê đầy đủ `200` episodes (`seed=42`, `window=20`) kèm 5W1H |
| **Biểu đồ & Media Phase 1** | [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png), [cartpole_hud_demo.png](../experiments/random_baseline/plots/cartpole_hud_demo.png), [mountaincar_hud_demo.png](../experiments/random_baseline/plots/mountaincar_hud_demo.png) · Demo videos: [cart_poly_no_truncate.mp4](../experiments/random_baseline/media/cart_poly_no_truncate.mp4), [cart_poly_truncate.mp4](../experiments/random_baseline/media/cart_poly_truncate.mp4), [cartpole_config_terminate.mp4](../experiments/random_baseline/media/cartpole_config_terminate.mp4), [mountain_car_truncate.mp4](../experiments/random_baseline/media/mountain_car_truncate.mp4) *(MountainCar: `no truncate = truncate` vì dễ nhìn)*, [mountain_car_config_terminate.mp4](../experiments/random_baseline/media/mountain_car_config_terminate.mp4) | Phase 1 | Đường return 200 ep, ảnh chụp HUD 2 môi trường và 5 video minh họa điều kiện dừng `terminated`/`truncated` (mặc định, nới lỏng & bỏ truncate) |
| **Dữ liệu Phase 2** | [summary.csv](../experiments/phase2_model_audit/results/summary.csv), [coverage_grid.csv](../experiments/phase2_model_audit/results/coverage_grid.csv) | Phase 2 | Tổng hợp 6 mức `NB` tại `500k` mẫu (Q1 & Q2) và lưới đầy đủ 30 điểm `(NB × N)` |
| **Toàn vẹn Phase 2** | [cartpole_500k.meta.json](../experiments/phase2_model_audit/results/cartpole_500k.meta.json), [cartpole_500k.sha256](../experiments/phase2_model_audit/results/cartpole_500k.sha256), [nb_10/metrics.json](../experiments/phase2_model_audit/results/nb_10/metrics.json) *(cùng `nb_{4,6,8,14,18}`)* | Phase 2 | Metadata lấy mẫu, kiểm định `r==1.0`, checksum SHA-256 và chi tiết từng lưới `NB` |
| **Biểu đồ Phase 2** | [q1_coverage_vs_lambda.png](../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png), [q2_model_vs_real_dist.png](../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png) | Phase 2 | Hội tụ Coverage vs $\lambda$ lên $1 - e^{-\lambda}$ (Q1) và so sánh histogram 10k ep Model vs Real (Q2) |
| **Dữ liệu, Biểu đồ & Media Phase 3 (CSR DP)** | [toy_mdp_summary.json](../experiments/phase3_dp/results/toy_mdp_summary.json), [summary.json](../experiments/phase3_dp/results/summary.json), [nb_10/metrics.json](../experiments/phase3_dp/results/nb_10/metrics.json), [nb_14/metrics.json](../experiments/phase3_dp/results/nb_14/metrics.json), `nb_{10,14}/{convergence.csv, eval_vs_random.csv}`, `10` ảnh PNG ([convergence](../experiments/phase3_dp/plots/nb_10/convergence.png), [resources](../experiments/phase3_dp/plots/nb_10/resources.png), [eval_vs_random](../experiments/phase3_dp/plots/nb_10/eval_vs_random.png), [heatmap_V_pi](../experiments/phase3_dp/plots/nb_10/heatmap_V_pi.png), [visited_nsa_hist](../experiments/phase3_dp/plots/nb_10/visited_nsa_hist.png) cho cả `NB=10` & `NB=14`), và 3 video demo inference ([inference_3_algorithms.mp4](../experiments/phase3_dp/media/inference_3_algorithms.mp4), [win_at_500step.mp4](../experiments/phase3_dp/media/win_at_500step.mp4), [over_500step_no_truncate.mp4](../experiments/phase3_dp/media/over_500step_no_truncate.mp4)) | Phase 3 | Kiểm chứng Toy MDP, benchmark 3 subprocess (`VI`, `PI-iter`, `PI-spsolve` + OS Peak RSS), đánh giá `100` ep thật vs `10k` Random & 3 video HUD minh họa chiến lược DP (`NB=10`: so sánh 3 thuật toán, thắng 500/500 bước, và vượt 500 → `2,061` bước không truncate) |
| **Báo cáo trực quan, Slide & Notebook** | [FINAL_REPORT.md](reports/FINAL_REPORT.md), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [QUESTIONS.md](QUESTIONS.md), [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb), [02_lab1_basic_concepts.ipynb](../notebooks/02_lab1_basic_concepts.ipynb) | Phase 1–3 | Báo cáo tổng hợp Markdown & Slide thuyết trình 14 trang tự chứa 11 ảnh Base64 + 8 `Demo:` video links, 12 Q&A phản biện, notebook hoàn chỉnh chuẩn (`01`) & notebook cơ bản học hiểu (`02`) |
| **Dữ liệu Phase 3 (Study)** | [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [study_summary.json](../experiments/lab1_foundations/results/study_summary.json), [discrete_state_space_table.csv](../experiments/lab1_foundations/results/discrete_state_space_table.csv) | Phase 3 | Bảng chi tiết 33 runs 3-seed, tổng hợp VI vs PI vs Random và bảng trạng thái study |
| **Biểu đồ Phase 3** | [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png), [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png), [bin_sweep.png](../experiments/lab1_foundations/plots/bin_sweep.png), [sample_budget_sweep.png](../experiments/lab1_foundations/plots/sample_budget_sweep.png) | Phase 3 | So sánh điều khiển DP vs Random và tốc độ hội tụ Bellman residual của VI vs PI |
| **Audit chính thức** | [AUDIT_LAB1_PHASE1_PHASE2.md](../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md) | Phase 1, 2 | Báo cáo kiểm định mã nguồn, dữ liệu, kiến trúc Archetype B và ma trận tuân thủ quy tắc |

### 3.3. Artifact Runtime & Binary (Sinh khi chạy local, bị `.gitignore`)

Theo [.gitignore](../../../.gitignore#L33-L41) và [LOGGING_CHECKPOINT_RULES.md](../../../agents/rules/LOGGING_CHECKPOINT_RULES.md), toàn bộ thư mục `runs/` và mọi tệp `.npz`, `.pt` đều bị chặn tự động khỏi Git:
- `labs/lab1_rl_foundations/experiments/phase2_model_audit/results/cartpole_500k.npz` (`~14.4 MB`) và `nb_{4,6,8,10,14,18}/{counts_a0,counts_a1,n_sa}.npz` (xác minh qua `git check-ignore -v`).
- `labs/lab1_rl_foundations/experiments/phase3_dp/results/nb_{10,14}/dp_solution.npz` (mảng `V` & `pi` nén, bị chặn tự động bởi `.gitignore`).
- `labs/lab1_rl_foundations/experiments/{random_baseline,phase2_model_audit,phase3_dp,lab1_foundations}/runs/*`.

---

## 4. Rà soát chi tiết từng Phase

### 4.1. Phase 1 — Mục 1 đến Mục 3 (Cài đặt, Khảo sát môi trường, Random Agent)

- **Trạng thái:** **HOÀN THÀNH ĐẦY ĐỦ** — chuẩn hóa theo [PHASE1_REPORT.md](phases/PHASE1_REPORT.md) và tái lập hoàn toàn qua [phase1_random_baseline.py](../legacy/phase1_random_baseline.py).

> **5W1H — Phase 1 Random Agent Baseline (`200` episodes/môi trường, `seed = 42`, `window = 20`)**
> - **What**: Return trung bình ± SD, median, min/max, nửa đầu vs nửa sau (`100` ep đầu → `100` ep sau), tỉ lệ đạt mục tiêu và `terminated` / `truncated`.
> - **Why**: Tạo mốc chuẩn Random Agent cho Mục 1–3 và kiểm chứng không có hội tụ học tập.
> - **When**: Đo ngày `2026-12-15T23:13:05+07:00`, `200` episodes/môi trường, `seed = 42`.
> - **Where**: [phase1_summary.json](../experiments/random_baseline/results/phase1_summary.json), [cartpole-v1_rewards.png](../experiments/random_baseline/plots/cartpole-v1_rewards.png), [mountaincar-v0_rewards.png](../experiments/random_baseline/plots/mountaincar-v0_rewards.png); CPU Windows (`Python 3.13.14`, `gymnasium==1.4.0`).
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 1 và đánh giá học phần.
> - **How**: `action_space.seed(42)`, `reset(seed=42 + ep)`, `RandomAgent` chọn đều độc lập với quan sát, vẽ MA `window = 20`.

| Môi trường | Observation / Action | Mean ± Std | Min / Max | Nửa đầu → Nửa sau | `terminated` / `truncated` | Đạt mục tiêu |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CartPole-v1` | `Box(4,)` / `Discrete(2)` | **23.77 ± 14.05** *(chính xác `23.765`)* | `9 / 91` | `25.22 → 22.31` | `200 / 0` | `0 / 200 (0.0%)` |
| `MountainCar-v0` | `Box(2,)` / `Discrete(3)` | **-200.00 ± 0.00** | `-200 / -200` | `-200.00 → -200.00` | `0 / 200` | `0 / 200 (0.0%)` |

- **Kiểm tra câu hỏi [REQUIREMENT.md](REQUIREMENT.md):** Đủ 5/5 câu Mục 2 (kèm 2 ảnh HUD & 3 demo video) và 4/4 câu Mục 3 trong [PHASE1_REPORT.md](phases/PHASE1_REPORT.md).

---

### 4.2. Phase 2 — Mục 4.1 đến Mục 4.3 (MDP, Rời rạc hóa, Ước lượng Model-Based MDP)

- **Trạng thái:** **HOÀN THÀNH ĐẦY ĐỦ** — chuẩn hóa theo [PHASE2_REPORT.md](phases/PHASE2_REPORT.md) (tách bạch bảng chỉ số trạng thái rời rạc `0..9999 + TERM` ở Mục 4.2 với phần ước lượng & kiểm định $\hat{P}, \hat{R}$ ở Mục 4.3, **tuyệt đối không chạy DP/VI**).

> **5W1H — Phase 2 Model-Based MDP Audit (`N = 500,000` uniform samples, `seed = 42`, `NO DP/VI`)**
> - **What**: Độ phủ cặp $(s, a)$ thực đo vs lý thuyết Poisson $1 - e^{-\lambda}$, `n_min`, `SE_worst`, `nnz`, $\hat{R}$, và so sánh độ dài `10,000` episodes Random thuần trong $\hat{P}$ với `10,000` episodes thật (`22.26 ± 11.92`, `SE = 0.12`).
> - **Why**: Trả lời định lượng tác động của số bins (Mục 4.2), số mẫu cần thiết Q1 và độ chính xác mô hình Q2 (Mục 4.3).
> - **When**: Đo ngày `2026-12-15T23:13:27+07:00`, `seed = 42`, tập `cartpole_500k.npz` (SHA-256 `ba5e0a7e...`, `r == 1.0`, `0%` out-of-bounds, `7.72%` terminated).
> - **Where**: [summary.csv](../experiments/phase2_model_audit/results/summary.csv), [coverage_grid.csv](../experiments/phase2_model_audit/results/coverage_grid.csv), [q1_coverage_vs_lambda.png](../experiments/phase2_model_audit/plots/q1_coverage_vs_lambda.png), [q2_model_vs_real_dist.png](../experiments/phase2_model_audit/plots/q2_model_vs_real_dist.png); CPU Windows.
> - **Who**: Nhóm Lab 1 — phục vụ báo cáo Phase 2 và đánh giá học phần.
> - **How**: Lấy `500,000` mẫu đều trên `CARTPOLE_AUDIT_BOUNDS = [±2.4, ±3.0, ±12°, ±3.0]`, ước lượng ma trận thưa CSR trên 30 tổ hợp `(NB, N)`, mô phỏng 10k episodes thuần trong $\hat{P}$ và đo KS / Wasserstein-1.

| `NB` | $N_B^4$ | $\lambda$ | Coverage (%) | `n_min` (`SE_worst`) | Model Random (10k ep) | Wasserstein-1 / KS | `unseen_stop` (%) | Kết luận |
| ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :--- |
| `4` | `256` | `976.56` | `100.00` | `879` (`0.017`) | `13.53 ± 9.40` | `8.73 / 0.429` | `0.00` | Quá thô (discretization bias lớn) |
| `6` | `1,296` | `192.90` | `100.00` | `146` (`0.041`) | `15.40 ± 9.80` | `6.85 / 0.335` | `0.00` | Thô, cải thiện dần |
| `8` | `4,096` | `61.04` | `100.00` | `33` (`0.087`) | `16.81 ± 10.21` | `5.44 / 0.273` | `0.00` | Phủ dày, sai số vừa |
| **`10`** | **`10,000`** | **`25.00`** | **`100.00`** | **`9` (`0.167`)** | **`17.48 ± 10.26`** | **`4.77 / 0.235`** | **`0.00`** | **Baseline chuẩn an toàn (khuyến nghị)** |
| `14` | `38,416` | `6.51` | `99.86` | `0` (`N/A`) | `19.14 ± 10.89` | `3.12 / 0.158` | `1.18` | Gần thật nhất ở `500k`, bắt đầu hở đuôi |
| `18` | `104,976` | `2.38` | `90.75` | `0` (`N/A`) | `9.02 ± 6.77` | `13.24 / 0.610` | **`81.80`** | **Sụp đổ do thưa mẫu (bác bỏ ở 500k)** |

- **Kiểm tra câu hỏi [REQUIREMENT.md](REQUIREMENT.md):** Đủ 6/6 câu (4.1, 4.2, 4.3), có bảng chỉ số trạng thái rời rạc `0..9999 + TERM`, định nghĩa Sample và ví dụ tra cứu CSR thực tế (`5555`, `5595`) trong [PHASE2_REPORT.md](phases/PHASE2_REPORT.md).

---

### 4.3. Phase 3 — Mục 4.4 đến hết Mục 5 (Dynamic Programming, Đánh giá & Bản chất thuật toán)

- **Trạng thái:** **HOÀN THÀNH ĐẦY ĐỦ** — gồm báo cáo chuyên sâu [PHASE3_REPORT.md](phases/PHASE3_REPORT.md) trên ma trận CSR Phase 2 (`NB ∈ {10, 14}`, `experiments/phase3_dp/`) song song với pipeline Study 3-seed ([ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md), `experiments/lab1_foundations/`).

#### Bảng 4.3a — Phase 3 CSR Dynamic Programming trên mô hình Phase 2 (`NB ∈ {10, 14}`, `γ = 0.99`, `ε = 1e-6`, `ε_eval = 1e-7`, `3` subprocess/phương pháp)

| `NB` | Phương pháp | Vòng ngoài | Tổng sweep | Wall-clock (`mean ± std`) | Peak RSS (`+Δ` bộ giải) | Eval thật `100 ep` vs Random `22.26 ± 11.92` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`10`** | **`VI`** | `969` | `969` | **`0.905 ± 0.051s`** | **`126.1 MB`** (`+0.2 MB`) | **`329.23 ± 114.11`** (`14.8×`, `min=157`, `17%` đạt `500`, `0/100` đổ gậy) |
| **`10`** | **`PI-iter`** | **`8`** | `4,676` | `1.015 ± 0.036s` | `129.4 MB` (`+3.7 MB`) | Khớp `100.00%` `π_VI` (`max\|V_iter - V_direct\| = 6.64e-6 < 1e-5`) |
| **`10`** | **`PI-spsolve`** | **`8`** | `8` solves | `10.099 ± 0.365s` | **`227.3 MB`** (`+101.6 MB`) | Khớp `100.00%` `π_VI` (tốn RAM do LU fill-in) |
| **`14`** | **`VI`** | `1,376` | `1,376` | **`4.240 ± 0.442s`** | **`132.9 MB`** (`+6.2 MB`) | `325.32 ± 119.64` (`14.6×`, `min=138`, `18%` đạt `500`, `21.98%` state `V≥99`) |
| **`14`** | **`PI-iter`** | **`11`** | `9,774` | `6.310 ± 0.066s` | `140.4 MB` (`+13.1 MB`) | Khớp `100.00%` `π_direct` (`max\|V_iter - V_direct\| = 1.96e-6 < 1e-5`) |
| **`14`** | **`PI-spsolve`** | **`11`** | `11` solves | **`120.201 ± 11.126s`** | **`516.5 MB`** (`+389.0 MB`) | Bùng nổ thời gian (`28.3×` VI) & Peak RSS do LU fill-in |

> **5W1H — Phase 3 Dynamic Programming (VI vs PI) & Control Evaluation vs Random (3-Seed Study)**
> - **What**: Chi phí lập kế hoạch (`iterations`, `evaluation_sweeps`, `backups`, `wall_seconds`, tỷ lệ hội tụ) và hiệu năng điều khiển trên Gymnasium thực (`mean_reward`, `paired_gain`, `std_reward`, `p10_reward`, `max_reward`, `truncated_episodes`).
> - **Why**: So sánh VI vs PI (Mục 4.4), chứng minh mức cải thiện của DP so với Random Agent (Mục 4.5) và kiểm chứng khả năng mở rộng (Mục 5).
> - **When**: Đo ngày `2026-12-14T20:54:14+07:00`, 3 base seeds `[42, 10042, 20042]`, cấu hình tham chiếu `10` bins (biên Gym default `±4.8 / ±0.41888 / ±4.0`), `2.000` ep thu mẫu rollout, $\gamma=0.99$, tolerance $10^{-5}$.
> - **Where**: [study_summary.json](../experiments/lab1_foundations/results/study_summary.json), [study_runs.csv](../experiments/lab1_foundations/results/study_runs.csv), [cartpole_comparison.png](../experiments/lab1_foundations/plots/cartpole_comparison.png), [dp_convergence.png](../experiments/lab1_foundations/plots/dp_convergence.png); CPU Windows.
> - **Who**: Nhóm Lab 1 — phục vụ đánh giá học phần.
> - **How**: VI và PI giải trên cùng `EmpiricalMDP` với cùng ngưỡng dừng; thời gian đo bằng `perf_counter`; đánh giá điều khiển dùng `100` episodes ghép cặp `reset_seed` trên `CartPole-v1`.

#### Bảng 4.3b — So sánh Value Iteration vs Policy Iteration (Mục 4.4, Study 3-seed `10` bins)

| Thuật toán | Hội tụ (33 runs) | Vòng lặp ngoài | Lượt Policy Evaluation | Tổng Backups | Thời gian (`perf_counter`) | Khớp hành động VI–PI | $\max \|V_{\text{VI}} - V_{\text{PI}}\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration (VI)** | `33 / 33` | `1.146,0 ± 0,0` | — | `443.507 ± 27.368` | **`83,92 ± 56,39 ms`** | `98,31 ± 1,47%` | `0,000995` |
| **Policy Iteration (PI)** | `33 / 33` | **`6,67 ± 0,58`** | `5.566,3 ± 517,1` | `1.075.057 ± 49.156` | `130,74 ± 63,66 ms` | `98,31 ± 1,47%` | `0,000995` |

#### Bảng 4.3c — Đánh giá & so sánh Policy DP vs Random Agent trên `CartPole-v1` (Mục 4.5, Study 3-seed)

| Chiến lược | Mean Return ± SD giữa seed | Mức tăng ghép cặp (`paired_gain`) | SD giữa episode (TB) | Phân vị 10% (`p10`) | Max Return (TB) | Chạm TimeLimit 500 (`truncated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Agent** | `23,17 ± 1,63` | `0,00` *(mốc 3-seed)* | `13,71` | `11,63` | `79,33` | `0,00 / 100` |
| **Value Iteration** | **`178,13 ± 9,98`** | **`+154,96 ± 8,74`** (`~7,69×`) | `73,64` | **`111,23`** | **`500,00`** | `2,67 / 100` |
| **Policy Iteration** | **`178,13 ± 9,98`** | **`+154,96 ± 8,74`** (`~7,69×`) | `73,64` | **`111,23`** | **`500,00`** | `2,67 / 100` |

- **Kiểm tra câu hỏi [REQUIREMENT.md](REQUIREMENT.md):** Đủ 2/2 câu so sánh Mục 4.4, đủ 3/3 tiêu chí đánh giá Mục 4.5 và đủ 5/5 câu hỏi bản chất thuật toán Mục 5 trong cả [PHASE3_REPORT.md](phases/PHASE3_REPORT.md) (kèm [QUESTIONS.md](QUESTIONS.md) & [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html)) và [ANALYSIS_ANSWERS.md](reports/ANALYSIS_ANSWERS.md#5-value-iteration-và-policy-iteration).

---

## 5. Từ điển chỉ số (5W1H Metric Description Pairs)

Theo quy chuẩn [RESULTS_REPORTING.md §3](../../../agents/rules/RESULTS_REPORTING.md#3-metric-description-pairs):

| Chỉ số | Mô tả 5W1H (What / How / Why) |
| :--- | :--- |
| `mean_reward` / `std_reward` | **What**: Trung bình và độ lệch chuẩn tổng reward chưa chiết khấu mỗi episode. **How**: Phase 1 trên `200` ep (`seed=42`); Phase 3 trên `100` ep × 3 seeds. **Why**: Thước đo hiệu năng và độ ổn định chính. |
| `lam` ($\lambda$) | **What**: Số mẫu trung bình trên mỗi cặp $(s, a)$ ở Phase 2. **How**: $\lambda = N / (2 N_B^4)$. **Why**: Biến điều khiển trực tiếp độ phủ Poisson $1 - e^{-\lambda}$ và phương sai ước lượng. |
| `coverage_pct` / `n_min` / `se_worst` | **What**: Tỷ lệ cặp $(s, a)$ có ít nhất 1 mẫu, số mẫu ít nhất tại cặp yếu nhất và cận trên sai số chuẩn `0.5 / sqrt(n_min)`. **How**: Tính trên ma trận đếm CSR `n_sa`. **Why**: Phát hiện lỗ hổng dữ liệu và sai số đuôi. |
| `wasserstein_dist` / `ks_stat` / `unseen_stop_pct` | **What**: Khoảng cách phân phối giữa `10k` ep Random trong $\hat{P}$ với `10k` ep thật và tỉ lệ dừng sớm do gặp cặp chưa từng thấy. **How**: `scipy.stats.wasserstein_distance`, `ks_2samp` và đếm `unseen_stops`. **Why**: Đo độ trung thực động lực học đa bước mà không cần DP. |
| `paired_gain` | **What**: Mức tăng return của DP so với Random trên cùng tập `reset_seed` CartPole (Phase 3). **How**: $\frac{1}{N}\sum_i (R_{\text{DP}}^{(i)} - R_{\text{Random}}^{(i)})$. **Why**: Loại bỏ nhiễu trạng thái khởi tạo. |
| `iterations` / `evaluation_sweeps` / `backups` / `wall_seconds` | **What**: Chi phí vòng lặp, số lượt quét, tổng số cập nhật Bellman và thời gian CPU (`perf_counter`) của VI vs PI. **How**: Ghi trực tiếp trong `solve_vi` / `solve_pi`. **Why**: So sánh tốc độ hội tụ và chi phí tính toán. |

---

## 6. Tồn đọng, Rủi ro & Hành động đề xuất trước khi nộp

*(Đối chiếu đầy đủ với kế hoạch hành động trong [AUDIT_LAB1_PHASE1_PHASE2.md §12](../../../docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md#12-prioritized-action-plan).)*

| # | Hạng mục tồn đọng | Mức độ | Phạm vi | Trạng thái / Hành động đề xuất |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **Tách báo cáo Phase 3 & nối Phase 2 CSR sang Phase 3 DP** | Đã xử lý | Phase 3 | **HOÀN TẤT (`2026-12-21`)** — đã bổ sung [PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [run_phase3_dp.py](../legacy/run_phase3_dp.py), [FINAL_REPORT_SLIDE.html](presentation/FINAL_REPORT_SLIDE.html), [QUESTIONS.md](QUESTIONS.md) và [01_lab1_foundations_walkthrough.ipynb](../notebooks/01_lab1_foundations_walkthrough.ipynb) (`L1A-3`). |
| 2 | **Nhật ký AI–Human của các thành viên khác** | Trung bình | Quản trị nhóm | [huy.md](../../../docs/AI-Human-logs/huy.md) đã hoàn tất; cần hoàn thiện [nhat.md](../../../docs/AI-Human-logs/nhat.md) và cập nhật [thanh.md](../../../docs/AI-Human-logs/thanh.md) (`L1A-8`). |
| 3 | **Vệ sinh cấu hình repo chung** | Nhỏ | Repo chung | Đồng bộ `requires-python` trong [pyproject.toml](../../../pyproject.toml#L10) (`L1A-5`), sửa 3 liên kết `../../labs/...` trong [DESIGN.md](../../../docs/DESIGN.md#L107-L109) và gộp [pytest.ini](../../../pytest.ini) (`L1A-8`). |

---

## 7. Lệnh tái lập & Kiểm chứng

Chạy từ thư mục gốc repository (`Reinforcement_Learning_Course`):

```powershell
# 1. Tái lập Phase 1 (khảo sát môi trường + Random Agent 200 ep, seed=42, window=20)
python -m labs.lab1_rl_foundations.legacy.phase1_random_baseline --env both --episodes 200 --seed 42 --window 20
# Demo HUD trực quan (chạy cục bộ có giao diện Pygame):
python -m labs.lab1_rl_foundations.legacy.demo_cartpole_hud
python -m labs.lab1_rl_foundations.legacy.demo_mountaincar_hud

# 2. Tái lập Phase 2 (500k uniform samples, 6 NB x 5 N, Q1 Coverage vs lambda & Q2 Model vs Real, NO DP/VI)
python -m labs.lab1_rl_foundations.legacy.run_phase2_audit --sampling uniform --seed 42

# 3. Tái lập Phase 3 CSR Dynamic Programming trên mô hình Phase 2 (NB=10 & 14, 3 subprocess/phương pháp)
python -m labs.lab1_rl_foundations.legacy.run_phase3_dp --bins 10 14 --runs 3 --gamma 0.99 --eps 1e-6 --eps-eval 1e-7 --seed 42

# 4. Tái lập Phase 3 Study 3-seed (VI/PI vs Random trên config_lab1.yaml)
python -m labs.lab1_rl_foundations.legacy.run_lab1
python -m labs.lab1_rl_foundations.legacy.run_study

# 5. Kiểm thử tự động toàn dự án & kiểm tra import
python -c "import src, labs; print('Imports OK')"
python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu" -v
```
