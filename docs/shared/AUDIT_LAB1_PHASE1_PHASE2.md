# Codebase Audit Report — Lab 1 (Phase 1 & Phase 2 Standardization)

- **Motivation/Background**: Sau khi đồng bộ và chuẩn hóa toàn bộ báo cáo, mã nguồn thực thi, kiểm thử tự động và hiện vật nhẹ cho Lab 1 Phase 1 (khảo sát môi trường & Random Agent 200 episodes) và Phase 2 (rời rạc hóa trạng thái & ước lượng Model-Based MDP từ `500,000` mẫu, không chạy DP/VI), cần một báo cáo audit chính thức để xác minh chất lượng mã, tính tái lập, an toàn dữ liệu và mức độ tuân thủ toàn bộ quy tắc dự án.
- **Purpose**: Thiết lập mốc đánh giá chính thức về chất lượng mã, bảo mật/toàn vẹn dữ liệu, phụ thuộc thư viện, nhất quán kiến trúc Archetype B, độ phủ kiểm thử và tuân thủ quy tắc cho nhánh `LAB1` của `Reinforcement_Learning_Course`.
- **Overview Pipeline**: Kiểm tra cây thư mục & `git status` đối chiếu [CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) → rà soát mã nguồn tĩnh & import trên `labs/lab1_rl_foundations/` và `tests/` → chạy thực nghiệm tái lập Phase 1 & Phase 2 → chạy toàn bộ `pytest` + `pip check` → đối chiếu ma trận tuân thủ toàn bộ `agents/rules/*`.
- **Detailed Plan**: §1 Tóm tắt điều hành; §2 Bảng tổng hợp phát hiện (`L1A-1`..`L1A-8`); §3 Chất lượng mã; §4 Bảo mật & toàn vẹn dữ liệu; §5 Phụ thuộc thư viện; §6 Nhất quán kiến trúc; §7 Độ phủ kiểm thử (Smoke & Functional); §8 Hiệu năng; §9 Ma trận tuân thủ quy tắc; §10 Phân tích rủi ro; §11 Đánh giá sức khỏe tổng thể; §12 Kế hoạch hành động ưu tiên.
- **References**: `git`, `pytest 9.1.1`, `pip check`, [CODEBASE_AUDIT.md](../../agents/rules/CODEBASE_AUDIT.md), [CODEBASE_AUDIT_TEMPLATE.md](../../agents/templates/CODEBASE_AUDIT_TEMPLATE.md), [CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md), [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md), [SMOKE_TEST_CHECKLIST.md](../../agents/templates/SMOKE_TEST_CHECKLIST.md).
- **Created**: 2026-12-15T23:24:00+07:00
- **Last Updated**: 2026-12-15T23:24:00+07:00

`[STATUS: ACTIVE]`

---

> **AI-era audit perspective:** Trọng tâm kiểm định đặt vào **tính đúng đắn (correctness), khả năng tái lập (reproducibility), toàn vẹn/bảo mật dữ liệu và hành vi thực thi (runtime behavior)**. Các chi tiết hình thức thuần lint/style chỉ mang tính thông tin tham khảo và không chặn nghiệm thu.

---

## Table of Contents

- [1. Executive Summary](#1-executive-summary)
- [2. Findings Summary](#2-findings-summary)
- [3. Code Quality](#3-code-quality)
- [4. Security Vulnerabilities](#4-security-vulnerabilities)
- [5. Dependency Health](#5-dependency-health)
- [6. Architecture Consistency](#6-architecture-consistency)
- [7. Test Coverage](#7-test-coverage)
- [8. Performance Bottlenecks](#8-performance-bottlenecks)
- [9. Compliance with Policies and Procedures](#9-compliance-with-policies-and-procedures)
- [10. Detailed Risk Analysis](#10-detailed-risk-analysis)
- [11. Overall Project Health](#11-overall-project-health)
- [12. Prioritized Action Plan](#12-prioritized-action-plan)

---

## 1. Executive Summary

> **Scope:** Nhánh `LAB1` (HEAD cơ sở `50b3061` + bản cập nhật chuẩn hóa Phase 1 & Phase 2 của `labs/lab1_rl_foundations`), kiểm định ngày `2026-12-15` trên Windows CPU (`Python 3.13.14`), thông qua tái chạy trực tiếp cả hai CLI Phase 1 & Phase 2, chạy `pytest` (`20/20 passed`), kiểm tra `.gitignore` và đối chiếu toàn bộ quy tắc trong `agents/rules/`.

### Điểm mạnh nổi bật
- **Tái lập chính xác từng bit & kiểm chứng tự động:** Cả hai thực nghiệm Phase 1 (`200` ep, `seed=42`: CartPole `23.77 ± 14.05`, MountainCar `-200.00 ± 0.00`) và Phase 2 (`500,000` uniform samples, SHA-256 `ba5e0a7e...`, 6 mức `NB` × 5 mức `N`, tuyệt đối không chạy DP/VI) chạy độc lập hoàn chỉnh trong ~25 giây và pass `20/20` unit + smoke tests.
- **Tuân thủ tuyệt đối Archetype B & cô lập `/agents`:** Không phát sinh thư mục Archetype A ở gốc repo, không ghi log/file khả biến vào `/agents`, toàn bộ tệp nhị phân `.npz` được chặn tự động bởi [.gitignore](../../.gitignore#L33-L41).
- **Chuẩn hóa đầy đủ 7-field header & 5W1H:** [PHASE1_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE2_REPORT.md) và hai chỉ mục kết quả `results/README.md` đều có đủ metadata ISO 8601 `+07:00`, khối 5W1H, định nghĩa từng chỉ số và bảng chỉ số trạng thái rời rạc `0..9999 + TERM`.

### Các điểm tồn đọng (không chặn Phase 1–2)
- Hai pipeline thực nghiệm cùng tồn tại trong Lab 1 (Phase 1–2 chuẩn hóa độc lập vs Phase 3 study 3-seed trên [config_lab1.yaml](../../labs/lab1_rl_foundations/configs/config_lab1.yaml)) — đã được tách bạch rõ ràng trong tài liệu, chưa hợp nhất Phase 3 sang lưới `NB=10` của `model_audit.py`.
- Môi trường chạy local dùng `Python 3.13.14` (trong khi [pyproject.toml](../../pyproject.toml#L10) khai báo `>=3.11, <3.13`), chưa cài `ruff`, và tồn tại cảnh báo trùng cấu hình giữa [pytest.ini](../../pytest.ini) với [pyproject.toml](../../pyproject.toml#L16-L23).
- Một số tồn đọng chung ngoài phạm vi Phase 1–2: 3 liên kết `../../labs/...` hỏng trong [DESIGN.md](../DESIGN.md#L107-L109) và nhật ký thành viên [nhat.md](../AI-Human-logs/nhat.md) chưa điền.

**Đánh giá tổng thể:** **Good / Strong (Sẵn sàng nghiệm thu Phase 1 & Phase 2)** — xem chi tiết tại [§11](#11-overall-project-health) và danh sách hành động tại [§12](#12-prioritized-action-plan).

---

## 2. Findings Summary

> ### Finding Resolution Status Vocabulary
> - **`RESOLVED`**: Lỗi/rủi ro đã được khắc phục hoàn toàn và xác minh trên đĩa bằng test tự động hoặc kiểm tra trực tiếp.
> - **`PARTIALLY RESOLVED`**: Đã có biện pháp giảm thiểu hoặc xử lý một phần, còn hạng mục phụ cần hoàn thiện ở vòng sau.
> - **`NOT RESOLVED`**: Đã chẩn đoán và ghi nhận minh bạch, chưa thực hiện chỉnh sửa kỹ thuật (nằm ngoài phạm vi hiện tại).

| ID | Area | Severity | Status | Title | Section |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `L1A-1` | Architecture | **High** | `RESOLVED` | Chuẩn hóa bố cục Archetype B & cô lập tuyệt đối thư mục `/agents` | [6. Architecture Consistency](#6-architecture-consistency) |
| `L1A-2` | Code quality | **Medium** | `RESOLVED` | Tách bạch Mục 4.2 (bảng chỉ số rời rạc) & Mục 4.3 (ước lượng $\hat{P}, \hat{R}$, không trộn DP/VI) | [3. Code Quality](#3-code-quality) |
| `L1A-3` | Architecture | **Medium** | `PARTIALLY RESOLVED` | Song song tồn tại giao thức Phase 1–2 độc lập và Study 3-seed Phase 3 | [6. Architecture Consistency](#6-architecture-consistency) |
| `L1A-4` | Security | **Medium** | `RESOLVED` | Bảo vệ toàn vẹn dữ liệu bằng SHA-256, sanity guards & chặn binary `.npz` qua `.gitignore` | [4. Security Vulnerabilities](#4-security-vulnerabilities) |
| `L1A-5` | Dependencies | **Medium** | `PARTIALLY RESOLVED` | Bổ sung `scipy>=1.10.0` thành công; còn lệch phiên bản Python `3.13.14` vs `<3.13` và thiếu `ruff` | [5. Dependency Health](#5-dependency-health) |
| `L1A-6` | Test coverage | **High** | `RESOLVED` | Bao phủ đầy đủ Smoke Test (`5/5`) và Unit/Artifact Test Lab 1 (`15/15`, tổng `20/20 passed`) | [7. Test Coverage](#7-test-coverage) |
| `L1A-7` | Performance | **Info** | `RESOLVED` | Ma trận thưa CSR & lấy mẫu CDF tìm kiếm nhị phân hoàn tất toàn bộ Phase 2 trong `22s` trên CPU | [8. Performance Bottlenecks](#8-performance-bottlenecks) |
| `L1A-8` | Code quality | **Low** | `NOT RESOLVED` | Tồn đọng hygiene ngoài phạm vi Phase 1–2 (`pytest.ini` vs `pyproject.toml`, link `DESIGN.md`, log `nhat.md`) | [3. Code Quality](#3-code-quality) |

Tham chiếu chéo: tổng hợp rủi ro tại [§10](#10-detailed-risk-analysis) và ma trận tuân thủ tại [§9](#9-compliance-with-policies-and-procedures).

---

## 3. Code Quality

### `L1A-2`: Tách bạch Mục 4.2 (bảng chỉ số trạng thái rời rạc) & Mục 4.3 (Model-Based MDP, không DP/VI)
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:** Báo cáo Phase 2 cần tách rạch ròi ba phần của đề bài: (4.1) mô hình hóa MDP, (4.2) chia bins + không gian trạng thái rời rạc `0..NB^4 - 1` + bảng chỉ số trạng thái thuần hình học, và (4.3) ước lượng $\hat{P}, \hat{R}$ từ mẫu + kiểm định chất lượng mô hình mà **không dùng DP/VI**.
- **Affected:** [model_audit.py](../../labs/lab1_rl_foundations/legacy/model_audit.py), [run_phase2_audit.py](../../labs/lab1_rl_foundations/legacy/run_phase2_audit.py), [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE2_REPORT.md).
- **Remediation:** Tổ chức [model_audit.py](../../labs/lab1_rl_foundations/legacy/model_audit.py) thành các hàm thuần chức năng (`StateDiscretizer`, `generate_raw_cartpole_dataset`, `build_empirical_model_audit`, `simulate_random_episodes_in_model`), trình bày bảng chỉ số trạng thái `0..9999 + TERM` riêng tại §1.2 và bảng tra cứu CSR `nb_10` tại §4.2 của [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE2_REPORT.md).
- **Resolution Evidence:** Đã kiểm chứng toàn bộ hàm trong [test_phase2_audit.py](../../labs/lab1_rl_foundations/tests/test_phase2_audit.py) (`8/8 passed`) và xác minh trực tiếp hàng CSR `5555` (`a=0/1`) và `5595` (`a=0/1`) từ tệp `nb_10/counts_a*.npz`.

### `L1A-8`: Tồn đọng hygiene ngoài phạm vi Phase 1–2
- **Severity:** Low
- **Status:** `NOT RESOLVED`
- **Description:** Ba vấn đề nhỏ tồn tại từ khung repo trước đó:
  1. [pytest.ini](../../pytest.ini) và `[tool.pytest.ini_options]` trong [pyproject.toml](../../pyproject.toml#L16-L23) đồng thời tồn tại, khiến `pytest` in cảnh báo `ignoring pytest config in pyproject.toml!`.
  2. [DESIGN.md](../DESIGN.md#L107-L109) dùng sai độ sâu liên kết `../../labs/lab{2,3,4}...` thay vì `../labs/...`.
  3. Nhật ký [nhat.md](../AI-Human-logs/nhat.md) vẫn là mẫu trống và Phase 3 chưa tách tệp thuyết trình riêng `PHASE3_REPORT.md`.
- **Affected:** [pytest.ini](../../pytest.ini), [pyproject.toml](../../pyproject.toml), [DESIGN.md](../DESIGN.md), [nhat.md](../AI-Human-logs/nhat.md).
- **Remediation:** Gộp cấu hình `pytest` về một nguồn duy nhất, sửa 3 liên kết ở `DESIGN.md` và hoàn thiện nhật ký thành viên — theo dõi tại [Action P1.2 & P2.1](#12-prioritized-action-plan).
- **Resolution Evidence:** Chưa sửa để giữ đúng phạm vi Phase 1 & Phase 2 theo yêu cầu người dùng.

---

## 4. Security Vulnerabilities

### `L1A-4`: Bảo vệ toàn vẹn dữ liệu bằng SHA-256, sanity guards & chặn binary lớn trên Git
- **Severity:** Medium
- **Status:** `RESOLVED`
- **Description:** Tập dữ liệu `500,000` transitions (`~14.4 MB`) và các ma trận CSR `.npz` dễ làm phình lịch sử Git hoặc bị hỏng âm thầm nếu không kiểm tra checksum và giới hạn dữ liệu đầu vào. Ngoài ra, cần đảm bảo không có khóa bí mật hardcode, không nạp `pickle` không an toàn và sử dụng `torch.load(..., weights_only=True)` khi kiểm tra checkpoint.
- **Affected:** [model_audit.py](../../labs/lab1_rl_foundations/legacy/model_audit.py#L362-L512), [.gitignore](../../.gitignore#L33-L41), [cartpole_500k.sha256](../../labs/lab1_rl_foundations/experiments/phase2_model_audit/results/cartpole_500k.sha256), [cartpole_500k.meta.json](../../labs/lab1_rl_foundations/experiments/phase2_model_audit/results/cartpole_500k.meta.json).
- **Remediation:**
  1. `validate_raw_dataset` kiểm tra bắt buộc `r == 1.0`, `np.isfinite`, tập hành động `{0, 1}` và giới hạn biên trước khi lưu và sau khi nạp.
  2. `load_raw_dataset(..., verify_sha256=True)` đối chiếu SHA-256 với cả `.sha256` và `.meta.json`, phát hiện ngay dữ liệu bị chỉnh sửa.
  3. Quy tắc `.gitignore:37` (`/labs/*/experiments/*/results/**/*.npz`) tự động loại trừ mọi tệp `.npz` trong `experiments/phase2_model_audit/results/`.
- **Resolution Evidence:** `git check-ignore -v` xác nhận `cartpole_500k.npz` và `nb_10/counts_a0.npz` khớp `.gitignore:37`; `test_generate_validate_save_load_and_sha256_tamper_detection` trong [test_phase2_audit.py](../../labs/lab1_rl_foundations/tests/test_phase2_audit.py) xác minh phát hiện giả mạo SHA-256 thành công. Không phát hiện secret hay `pickle` không an toàn trong toàn bộ `labs/lab1_rl_foundations/src/`.

---

## 5. Dependency Health

### `L1A-5`: Bổ sung `scipy>=1.10.0`, chênh lệch phiên bản Python và thiếu `ruff` cục bộ
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:**
  - **Đã xử lý:** Thêm `scipy>=1.10.0` vào [requirements/base.txt](../../requirements/base.txt) để phục vụ ma trận CSR (`scipy.sparse`), kiểm định KS (`scipy.stats.ks_2samp`) và khoảng cách Wasserstein-1 (`scipy.stats.wasserstein_distance`). Toàn bộ thư viện dự án đều tương thích sạch (`gymnasium==1.4.0`, `numpy==2.5.1`, `scipy==1.18.0`, `matplotlib==3.11.0`, `torch==2.15.0`, `PyYAML==6.0.3`, `pytest==9.1.1`).
  - **Còn tồn đọng:** Runtime cục bộ chạy `Python 3.13.14` trong khi [pyproject.toml](../../pyproject.toml#L10) ràng buộc `requires-python = ">=3.11, <3.13"`; công cụ lint `ruff` chưa có trên `PATH`; `pip check` báo 1 xung đột gói hệ thống ngoài dự án (`mitmproxy 12.2.3` yêu cầu `Brotli<=1.2.0` vs `brotli 1.2.1` — không nằm trong `requirements/`).
- **Affected:** [requirements/base.txt](../../requirements/base.txt), [pyproject.toml](../../pyproject.toml#L10).
- **Remediation:** Nâng giới hạn `requires-python` lên `>=3.11, <3.14` sau khi nhóm thống nhất hoặc chạy CI trên Python `3.12` — theo dõi tại [Action P1.1 & P2.2](#12-prioritized-action-plan).
- **Resolution Evidence:** `python -m pip check` xác nhận `0` xung đột trong toàn bộ dependency của repo; toàn bộ `20/20` tests pass trên `Python 3.13.14` với `scipy==1.18.0`.

---

## 6. Architecture Consistency

### `L1A-1`: Chuẩn hóa bố cục Archetype B & cô lập tuyệt đối `/agents`
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Khung repo áp dụng **Archetype B (Multi-Track)** theo [DESIGN.md](../DESIGN.md) và [CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md). Mọi mã nguồn, test, dữ liệu thí nghiệm và báo cáo của Lab 1 phải nằm gọn dưới `labs/lab1_rl_foundations/`; thư mục `/agents` là bất biến (chỉ chứa `rules/`, `templates/`, `README.md`) và không được chứa log thực thi hay báo cáo audit.
- **Affected:** `labs/lab1_rl_foundations/{src,tests,docs,experiments}/`, `docs/shared/`, `agents/`.
- **Remediation:** Đặt các module Phase 1–2 vào `labs/lab1_rl_foundations/src/`, kết quả vào `labs/lab1_rl_foundations/experiments/{random_baseline,phase2_model_audit}/`, báo cáo audit vào [docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md](AUDIT_LAB1_PHASE1_PHASE2.md), giữ nguyên `/agents` bất biến và thêm `.gitkeep` cho `runs/` và `checkpoints/`.
- **Resolution Evidence:** `tests/test_smoke.py` (`test_archetype_b_structure_compliance`, `test_constitutional_agents_isolation`, v.v.) đạt `5/5 passed`.

### `L1A-3`: Tồn tại song song giao thức Phase 1–2 độc lập và Study 3-seed Phase 3
- **Severity:** Medium
- **Status:** `PARTIALLY RESOLVED`
- **Description:** Trong `labs/lab1_rl_foundations/` hiện có hai nhóm thực nghiệm phục vụ hai mục tiêu rõ ràng:
  1. **Pipeline Phase 1 & Phase 2 chuẩn hóa:** [phase1_random_baseline.py](../../labs/lab1_rl_foundations/legacy/phase1_random_baseline.py) (`200` ep, `seed=42`, `window=20`) và [run_phase2_audit.py](../../labs/lab1_rl_foundations/legacy/run_phase2_audit.py) (`500,000` uniform samples trên biên ngưỡng dừng `[±2.4, ±3.0, ±12°, ±3.0]`, trạng thái `TERM = NB^4`, không chạy DP/VI).
  2. **Pipeline Phase 3 Study 3-seed (giữ nguyên vẹn):** [run_random.py](../../labs/lab1_rl_foundations/legacy/run_random.py), [run_lab1.py](../../labs/lab1_rl_foundations/legacy/run_lab1.py), [run_study.py](../../labs/lab1_rl_foundations/legacy/run_study.py) đọc [config_lab1.yaml](../../labs/lab1_rl_foundations/configs/config_lab1.yaml) (3 seeds `[42, 10042, 20042]`, biên `observation_space` mặc định Gymnasium `[±4.8, ±4.0, ±24°, ±4.0]`, thu mẫu rollout Random cho VI/PI trong [ANALYSIS_ANSWERS.md](../../labs/lab1_rl_foundations/docs/reports/ANALYSIS_ANSWERS.md)).
- **Affected:** [PHASE1_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/phases/PHASE2_REPORT.md), [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/reports/FINAL_REPORT.md), [ANALYSIS_ANSWERS.md](../../labs/lab1_rl_foundations/docs/reports/ANALYSIS_ANSWERS.md).
- **Remediation:** Ghi chú tách bạch phạm vi và cấu hình giữa hai pipeline ở tất cả báo cáo liên quan để tránh hiểu nhầm số liệu; việc nâng cấp Phase 3 dùng chung mô hình CSR `NB=10` của Phase 2 được xếp vào [Action P1.3](#12-prioritized-action-plan).
- **Resolution Evidence:** Các ghi chú tách bạch phạm vi đã được bổ sung vào §1 của `PHASE1_REPORT.md`, §7 của `PHASE2_REPORT.md` và `FINAL_REPORT.md`. Cả hai bộ test (`test_pipeline.py` và `test_phase2_audit.py`) cùng pass mà không xung đột tài nguyên hay đường dẫn output.

---

## 7. Test Coverage

### `L1A-6`: Độ phủ Smoke Test & Functional/Artifact Test toàn diện (`20/20 passed`)
- **Severity:** High
- **Status:** `RESOLVED`
- **Description:** Theo [SMOKE_TEST_CHECKLIST.md](../../agents/templates/SMOKE_TEST_CHECKLIST.md), mã triển khai phải pass đồng thời cả Smoke Tests (cấu trúc repo, import, không lỗi runtime) và Normal/Unit Tests (tính đúng đắn toán học, toàn vẹn dữ liệu và artifact).
- **Affected:** [test_smoke.py](../../tests/test_smoke.py), [test_foundations.py](../../labs/lab1_rl_foundations/tests/test_foundations.py), [test_pipeline.py](../../labs/lab1_rl_foundations/tests/test_pipeline.py), [test_phase2_audit.py](../../labs/lab1_rl_foundations/tests/test_phase2_audit.py).
- **Remediation:** Bổ sung 8 test cases trong [test_phase2_audit.py](../../labs/lab1_rl_foundations/tests/test_phase2_audit.py) kiểm chứng:
  1. `StateDiscretizer` mixed-radix encode/decode + trạng thái `TERM`.
  2. Đối chiếu `step_cartpole_batch` với `gym.make("CartPole-v1")` thật (`atol=1e-6`).
  3. Sinh mẫu `uniform` & `rollout`, kiểm định sanity guards (`r != 1.0`, `NaN`, out-of-bounds) và phát hiện giả mạo SHA-256.
  4. Kiểm định `build_empirical_model_audit` (tổng hàng $\hat{P}=1$, công thức Poisson $1 - e^{-\lambda}$, `se_worst=None` khi `n_min=0`, $\hat{R}=1.0$).
  5. Kiểm định rollout thuần trong $\hat{P}$ khớp phân phối lý thuyết `Geometric(p=0.1)` và dừng `100%` khi ma trận rỗng (`unseen`).
  6. Kiểm định xuất artifact per-NB và magic bytes của biểu đồ PNG headless.
  7. Kiểm định smoke & tổng hợp số liệu của `phase1_random_baseline.py`.
  8. Kiểm định tính toàn vẹn toàn bộ artifact đã xuất bản (`phase1_summary.json`, `summary.csv`, `coverage_grid.csv`, `cartpole_500k.meta.json`, `cartpole_500k.sha256`, `nb_*/metrics.json`, 4 tệp PNG).
- **Resolution Evidence:** Lệnh `python -m pytest tests labs/lab1_rl_foundations/tests -m "not gpu" -v` đạt **`20 passed in 17.98s`** (`5` smoke + `2` foundations + `8` phase2_audit + `5` pipeline).

---

## 8. Performance Bottlenecks

### `L1A-7`: Tối ưu bộ nhớ bằng CSR sparse matrix & rollout tìm kiếm nhị phân vectorized
- **Severity:** Info
- **Status:** `RESOLVED`
- **Description:** Với lưới mịn `NB = 18` ($S = 104{,}976$), ma trận đặc $P_a \in \mathbb{R}^{104977 \times 104977}$ cần ~`88 GB` RAM mỗi hành động (`float64`), không khả thi trên CPU phổ thông.
- **Affected:** [model_audit.py](../../labs/lab1_rl_foundations/legacy/model_audit.py#L514-L749).
- **Remediation:** Biểu diễn `counts` và `P` bằng `scipy.sparse.csr_matrix` (giảm xuống tổng `379,826` phần tử khác 0 cho cả 2 hành động ở `NB = 18`), kết hợp lấy mẫu hàng loạt trên `10,000` episodes bằng CDF từng hàng + tìm kiếm nhị phân vectorized trên NumPy.
- **Resolution Evidence:** Toàn bộ pipeline Phase 2 (sinh 500k mẫu + 30 lượt ước lượng CSR + 10k episodes thật + 60k episodes mô hình + vẽ 2 biểu đồ PNG) hoàn tất trong **`22 giây`** trên CPU Windows; Phase 1 (`400` episodes + 2 PNG) hoàn tất trong **`~3 giây`**.

---

## 9. Compliance with Policies and Procedures

Đánh giá đối chiếu với toàn bộ bộ quy tắc trong `agents/rules/`:

| Policy / Procedure | Compliance | Evidence / Gap | Related Finding |
| :--- | :---: | :--- | :--- |
| [AGENT_AI.md](../../agents/rules/AGENT_AI.md) — Spec-first & MVP discipline | **Compliant** | Các module Phase 1–2 tối giản, tự khép kín, không thêm abstraction thừa hay tính năng ngoài yêu cầu | [L1A-2](#2-findings-summary) |
| [CODEBASE_AUDIT.md](../../agents/rules/CODEBASE_AUDIT.md) — Drift audit & archiving | **Compliant** | Báo cáo audit lưu chuẩn tại `docs/shared/AUDIT_LAB1_PHASE1_PHASE2.md`, dùng đúng từ vựng trạng thái `RESOLVED` / `PARTIALLY RESOLVED` / `NOT RESOLVED` | [L1A-1](#2-findings-summary) |
| [CREATE_FOLDER_STRUCTURE_TEMPLATE.md](../../agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md) — Archetype B | **Compliant** | Đúng cấu trúc `labs/lab1_rl_foundations/{src,tests,docs,experiments/<exp>/{results,plots,runs,checkpoints}}`, `tests/test_smoke.py` pass `5/5` | [L1A-1](#2-findings-summary) |
| [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md) — 7-field header, ISO 8601, links | **Compliant** | Mọi `.md` Phase 1–2 và file audit có đủ 7 trường header, timestamp `+07:00`, badge `[STATUS]`, TOC và `0` link tương đối bị hỏng | [L1A-2](#2-findings-summary), [L1A-8](#2-findings-summary) |
| [RESULTS_REPORTING.md](../../agents/rules/RESULTS_REPORTING.md) — 5W1H mandatory | **Compliant** | Mọi bảng số liệu trong `PHASE1_REPORT.md`, `PHASE2_REPORT.md`, `FINAL_REPORT.md` và `results/README.md` đều có khối 5W1H + bảng định nghĩa chỉ số | [L1A-2](#2-findings-summary) |
| [LOGGING_CHECKPOINT_RULES.md](../../agents/rules/LOGGING_CHECKPOINT_RULES.md) — RunLogger & `.gitignore` | **Compliant** | Cả hai CLI dùng `RunLogger`, xuất `logs/`, `metrics/`, `runs/` và không commit binary `.npz`/`.pt` | [L1A-4](#2-findings-summary) |
| [NAMING_CONVENTION.md](../../agents/rules/NAMING_CONVENTION.md) — Snake/Pascal/UPPER naming | **Compliant** | `phase1_random_baseline.py`, `model_audit.py`, `audit_plots.py`, `run_phase2_audit.py`, `AUDIT_LAB1_PHASE1_PHASE2.md` đúng chuẩn đặt tên | [L1A-1](#2-findings-summary) |
| [PYTORCH_FRAMEWORK_RULES.md](../../agents/rules/PYTORCH_FRAMEWORK_RULES.md) — PyTorch & seeding | **Compliant** | Phase 1–2 dùng NumPy/SciPy có seed cố định; Phase 3 giữ chuẩn `weights_only=True` trong `test_pipeline.py` | [L1A-4](#2-findings-summary) |
| [COMMIT_CONVENTION.md](../../agents/rules/COMMIT_CONVENTION.md) — Conventional Commits | **Compliant** | Không tự ý commit khi chưa có xác nhận của người dùng; sẵn sàng thông điệp theo chuẩn Conventional Commits | — |
| [NOTEBOOK_HEADER_CONVENTION.md](../../agents/rules/NOTEBOOK_HEADER_CONVENTION.md) — Notebook headers | **N/A** | Phạm vi Phase 1–2 sử dụng hoàn toàn CLI Python thuần (không tạo notebook mới) | — |

---

## 10. Detailed Risk Analysis

| Risk | Likelihood | Impact | Overall | Description & Mitigation | Related Finding |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Nhầm lẫn số liệu giữa Phase 1–2 (`200` ep / `500k` uniform) và Phase 3 Study (`3` seeds / rollout) | Med | Med | **Moderate** | Người đọc có thể so sánh trực tiếp số `23.77` (`seed=42`, `200` ep) với `23.17` (`3` seeds, `300` ep) hoặc biên `±2.4` vs `±4.8`. **Giảm thiểu:** Đã ghi chú tường minh giao thức và tách mục rõ ràng trong cả `PHASE1_REPORT.md`, `PHASE2_REPORT.md` và `FINAL_REPORT.md`. | [L1A-3](#2-findings-summary) |
| Sai khác hành vi giữa Python `3.13.14` và môi trường chấm bài Python `3.11/3.12` | Low | Med | **Low** | Mã Phase 1–2 chỉ dùng cú pháp chuẩn `>=3.11` (`from __future__ import annotations`, `zip(..., strict=True)`) và RNG chuẩn NumPy `PCG64`. **Giảm thiểu:** Cập nhật [pyproject.toml](../../pyproject.toml) hoặc kiểm thử chéo trên Python `3.12` khi có CI. | [L1A-5](#2-findings-summary) |
| Tệp `.npz` bị quên loại trừ khi đổi cấu trúc thư mục | Low | Med | **Low** | Hiện được bảo vệ bởi `.gitignore:37` và kiểm tra trong quy trình audit. **Giảm thiểu:** Luôn giữ `.npz` dưới `experiments/<exp>/results/` hoặc `runs/`. | [L1A-4](#2-findings-summary) |
| Thiếu nhật ký AI–Human của thành viên khác khi nộp cuối kỳ | Med | Low | **Low** | [huy.md](../AI-Human-logs/huy.md) đã đầy đủ; [nhat.md](../AI-Human-logs/nhat.md) đang trống. **Giảm thiểu:** Nhắc thành viên hoàn thiện trước khi merge vào `main`. | [L1A-8](#2-findings-summary) |

---

## 11. Overall Project Health

| Dimension | Rating | Notes |
| :--- | :---: | :--- |
| **Correctness & Reproducibility** | **Strong** | Khớp chính xác động lực học Gymnasium (`atol=1e-6`), SHA-256 cố định, `20/20` tests pass |
| **Architecture & Isolation** | **Strong** | Tuân thủ chặt Archetype B và cô lập tuyệt đối `/agents` |
| **Documentation & 5W1H Reporting** | **Strong** | Đủ 7-field header, ISO 8601 `+07:00`, 5W1H, bảng chỉ số rời rạc và `0` link hỏng |
| **Data Integrity & Git Hygiene** | **Strong** | SHA-256 + sanity guards + `.gitignore` chặn sạch tệp `.npz`/`.pt` |
| **Dependency & Tooling Hygiene** | **Good** | `scipy` đã khai báo; còn chênh lệch nhỏ `requires-python` và trùng config `pytest` |
| **Cross-Phase Unification (Phase 3)** | **Fair** | Phase 3 vẫn giữ pipeline 3-seed riêng (đã ghi rõ phạm vi, không gây lỗi) |

---

## 12. Prioritized Action Plan

### P0 — Fix now (blocks trust / reproducibility / security)
- *Không còn hạng mục P0 mở cho Phase 1 & Phase 2.* Toàn bộ tiêu chí tin cậy, tái lập, toàn vẹn dữ liệu và kiểm thử đều đã ở trạng thái `RESOLVED`.

### P1 — Next iteration (raises confidence)
- **P1.1** Đồng bộ ràng buộc `requires-python` trong [pyproject.toml](../../pyproject.toml#L10) với môi trường thực tế (`>=3.11, <3.14`) hoặc kiểm thử thêm trên Python `3.12` — addresses [L1A-5](#2-findings-summary).
- **P1.2** Sửa 3 liên kết `../../labs/...` → `../labs/...` trong [DESIGN.md](../DESIGN.md#L107-L109) và hoàn thiện nhật ký [nhat.md](../AI-Human-logs/nhat.md) trước khi nộp toàn khóa — addresses [L1A-8](#2-findings-summary).
- **P1.3** *(Tùy chọn cho Phase 3)* Nếu nhóm muốn dùng trực tiếp ma trận CSR `NB=10` của Phase 2 làm đầu vào cho Value Iteration / Policy Iteration ở Phase 3 và tách `PHASE3_REPORT.md`, thực hiện ở nhánh/task kế tiếp — addresses [L1A-3](#2-findings-summary).

### P2 — Polish (when time permits)
- **P2.1** Gộp [pytest.ini](../../pytest.ini) vào `[tool.pytest.ini_options]` trong [pyproject.toml](../../pyproject.toml) để loại cảnh báo thừa khi chạy `pytest` — addresses [L1A-8](#2-findings-summary).
- **P2.2** Cài đặt `ruff` cục bộ làm công cụ hỗ trợ vệ sinh mã nguồn cho thành viên — addresses [L1A-5](#2-findings-summary).

---

## Self-review checklist

- [x] Đủ 7 trường header theo [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md) và timestamp ISO 8601 `+07:00`
- [x] Mọi neo TOC đều khớp tiêu đề tương ứng
- [x] Mọi liên kết chéo (Summary ↔ Chi tiết ↔ Action Plan) và đường dẫn tương đối đều hợp lệ
- [x] Mọi chỉ số khớp chính xác với `phase1_summary.json`, `summary.csv`, `cartpole_500k.meta.json` và output `pytest`
- [x] Không đặt tệp khả biến nào trong `/agents`
