# AI Usage Log — `Huy`

- **Motivation/Background**: Transparent documentation of AI collaboration ensures academic/engineering integrity, traceability of design decisions, and clear accountability for every contributor.
- **Purpose**: Record the AI tools, prompt goals, AI-generated components, human modifications, and validation methods for a single contributor.
- **Overview Pipeline**: Maintained in [docs/AI-Human-logs/huy.md](huy.md) and updated at each milestone or before submission per [AI_USAGE_LOG_TEMPLATE.md](../../agents/templates/AI_USAGE_LOG_TEMPLATE.md).
- **Detailed Plan**: §1 Contributor Summary; §2 AI Usage & Contribution Record; §3 Detailed Component Notes & Validation Evidence.
- **References**: [docs/AI-Human-logs/README.md](README.md), [AI_USAGE_LOG_TEMPLATE.md](../../agents/templates/AI_USAGE_LOG_TEMPLATE.md), [AGENT_AI.md](../../agents/rules/AGENT_AI.md), [MD_CONVENTION.md](../../agents/rules/MD_CONVENTION.md), [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md), [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md).
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-14T14:25:00+07:00

---

## 1. Contributor Summary

- **Contributor / Student Name:** `Huy`
- **Assigned Scope / Modules:** [Lab 1](../../labs/lab1_rl_foundations/README.md) — Yêu cầu & phân công 3-phase ([QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md)), rà soát codebase/Phase 2 và tổng hợp trạng thái ([FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md))
- **Tools Used:** `Antigravity CLI (Gemini)`
- **Main Purpose of AI Usage:** Rà soát drift codebase theo [CODEBASE_AUDIT.md](../../agents/rules/CODEBASE_AUDIT.md), kiểm chứng số liệu & liên kết của [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md), và lập báo cáo tổng hợp trạng thái 3-phase + bản đồ Input/Output/Artifact trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md)
- **Student Contribution:** Soạn yêu cầu Lab 1 và cấu trúc phân công 3-phase trong [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md), chỉ đạo audit codebase & audit bổ sung báo cáo Phase 2, kiểm soát phạm vi chỉnh sửa tối thiểu và rà soát báo cáo tổng hợp [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md)

---

## 2. AI Usage & Contribution Record

| # | Tools Used | Main Purpose | Student Contribution | Important AI-Generated Component | Prompt Purpose | Prompt Excerpt / Key Instructions | Student Modification | Validation Method |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Antigravity CLI (Gemini) | Audit codebase ban đầu & lập báo cáo tổng hợp trạng thái 3-phase của Lab 1 kèm chỉ mục report, artifact và bản đồ Input/Output | Soạn [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md) (yêu cầu Lab 1 và Mục 6 phân công 3-phase), kích hoạt quy trình audit & pre-code gate, định hướng nội dung cần rà soát | [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) | Rà soát trạng thái từng phase so với [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md) và xuất chỉ mục report, artifact, input/output | «Tui đã ghi yêu cầu lab1 agent có thể đọc, và mục 6 là phân công của tôi. Bạn thực rà soát các trạng thái các phase đã đạt gì, ghi chúng vô FINAL_REPORT.md» | Kiểm tra đối chiếu phạm vi 3-phase và phát hiện commit Phase 2 chưa được audit ở lần chạy đầu | Đối chiếu trực tiếp trên `src/`, `tests/`, `study_summary.json`, `study_runs.csv`, `phase1_summary.json`; kiểm tra toàn bộ liên kết nội bộ trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) (`0` link hỏng) |
| 2 | Antigravity CLI (Gemini) | Re-audit báo cáo Phase 2 mới ([PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md)) sau commit `a311350` / `1f1dc43` và cập nhật trạng thái trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) | Kéo/đồng bộ commit Phase 2, yêu cầu re-audit độc lập và khóa phạm vi chỉ cập nhật trạng thái (không tự ý sửa các báo cáo khác) | Cập nhật trạng thái Phase 2 trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) | Kiểm chứng tính chính xác số liệu/công thức/liên kết của [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md) và cập nhật [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) | «có các báo cáo phase2 mới do tui chưa up commit này nên chưa audit, hãy audit» → «chỉ bổ sung theo trạng thái» | Yêu cầu giữ nguyên các file khác, chỉ cập nhật phần trạng thái và bổ sung log AI–Human cá nhân | Chạy script Python đối chiếu 100% ví dụ ô `5455`, 5 lượt chuyển `(5455, 1)`, bước 30 (`-12.33°`), số liệu `bin_sweep`/`sample_budget_sweep` và neo dòng `discretized_mdp.py` (`14/14` link hợp lệ); kiểm tra `185/185` link trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) (`0` link hỏng) |

---

## 3. Detailed Component Notes & Validation Evidence

### Component 1: [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md)
- **Tools Used:** Antigravity CLI (Gemini)
- **Main Purpose:** Tổng hợp trung thực trạng thái hoàn thành của 3 phase (Mục 1–3, Mục 4.1–4.3, Mục 4.4–5) cùng chỉ mục báo cáo, bản đồ Input → Xử lý → Output, danh mục artifact (committed vs runtime) và danh sách tồn đọng trước khi nộp bài.
- **Student Contribution:** Định nghĩa phân công 3-phase tại [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md#6-phân-chia-3-phase), chỉ đạo kiểm tra lại sau khi có [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md), và kiểm soát phạm vi thay đổi.
- **Important AI-Generated Components:** [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md)
- **Prompt Purpose:** Rà soát trạng thái các phase của Lab 1 theo Mục 6 trong [QUESTION.md](../../labs/lab1_rl_foundations/docs/QUESTION.md), audit bổ sung [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md) và cập nhật đúng phần trạng thái.
- **Prompt Excerpt / Key Instructions:** «Tui đã ghi yêu cầu lab1 agent có thể đọc, và mục 6 là phân công của tôi. Bạn thực rà soát các trạng thái các phase đã đạt gì, ghi chúng vô FINAL_REPORT.md» · «có các báo cáo phase2 mới do tui chưa up commit này nên chưa audit, hãy audit» · «chỉ bổ sung theo trạng thái»
- **Student Modifications:** Giới hạn chặt phạm vi chỉ cập nhật trạng thái trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) và yêu cầu hoàn tất log AI–Human cá nhân.
- **Validation Methods:** Kiểm tra Git status (`git status --short`, `git log`), xác minh 100% số liệu & công thức mã hóa/ước lượng trong [PHASE2_REPORT.md](../../labs/lab1_rl_foundations/docs/PHASE2_REPORT.md) bằng Python đối chiếu [first_episode_trace.json](../../labs/lab1_rl_foundations/experiments/random_baseline/results/first_episode_trace.json) và [study_summary.json](../../labs/lab1_rl_foundations/experiments/lab1_foundations/results/study_summary.json), và kiểm tra tự động `185/185` liên kết nội bộ trong [FINAL_REPORT.md](../../labs/lab1_rl_foundations/docs/FINAL_REPORT.md) (`0` link hỏng).
