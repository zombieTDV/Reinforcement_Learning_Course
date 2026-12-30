# AI Usage Log — `Thanh`

- **Motivation/Background**: Transparent documentation of AI collaboration ensures academic/engineering integrity, traceability of design decisions, and clear accountability for every contributor.
- **Purpose**: Record the AI tools, prompt goals, AI-generated components, human modifications, and validation methods for a single contributor.
- **Overview Pipeline**: Copy this file into `docs/AI-Human-logs/Thanh.md` and update it at each milestone or before submission.
- **Detailed Plan**: §1 Contributor Summary; §2 AI Usage & Contribution Matrix; §3 Per-Task Log; §4 Validation Evidence.
- **References**: `docs/AI-Human-logs/README.md`, `agents/rules/AGENT_AI.md`, `agents/rules/MD_CONVENTION.md`.
- **Created**: 2026-12-09T16:30:00+07:00
- **Last Updated**: 2026-12-13T02:47:00+07:00

---

## 1. Contributor Summary

- **Contributor / Student Name:** `Thanh`
- **Assigned Scope / Modules:** [Lab 1](../../labs/lab1_rl_foundations/README.md)
- **Tools Used:** OpenAI Codex (GPT-6.2)
- **Main Purpose of AI Usage:** Triển khai, chạy thí nghiệm, kiểm tra và viết báo cáo Lab 1
- **Student Contribution:** `Thành viên bổ sung phần việc cá nhân sau khi đối chiếu báo cáo.`

---

## 2. AI Usage & Contribution Record

Bản ghi dưới đây mô tả phần hỗ trợ chung của Codex trong phiên hoàn thiện Lab 1.

| # | Tools Used | Main Purpose | Student Contribution | Important AI-Generated Component | Prompt Purpose | Prompt Excerpt / Key Instructions | Student Modification | Validation Method |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | OpenAI Codex (GPT-6.2) | Hoàn thiện Lab 1 theo đề và quy ước repo | Người yêu cầu cung cấp đề, repo, thư mục đích và danh sách nhóm. Phần đóng góp riêng đang chờ thành viên xác nhận. | [CLI Lab 1](../../labs/lab1_rl_foundations/legacy/run_lab1.py), [thí nghiệm](../../labs/lab1_rl_foundations/legacy/run_study.py), [báo cáo](../../labs/lab1_rl_foundations/docs/ANALYSIS_ANSWERS.md) | Hoàn thiện Lab 1 từ khảo sát môi trường đến phân tích VI/PI | Thực hiện Lab 1 theo đề, bao gồm Random Agent, mô hình MDP và so sánh VI/PI | Chưa có sửa đổi cá nhân được xác nhận trong phiên này | Codex chạy Ruff, pytest, thử ngắt/khôi phục, kiểm tra 33 run và tệp tổng hợp. [Trạng thái](../../labs/lab1_rl_foundations/docs/progress/LAB1_STATUS.md) |
| 2 | OpenAI Codex | Rà lại và đào sâu Phase 1 | Người yêu cầu chốt mục 1–3 và yêu cầu số liệu để trình bày | [CLI Random](../../labs/lab1_rl_foundations/legacy/run_random.py), [báo cáo ngắn](../../labs/lab1_rl_foundations/docs/PHASE1_REPORT.md) | Kiểm tra mức độ hoàn thành và bổ sung bằng chứng | «Mỗi bước, quá trình mình làm nên có câu chuyện để trình, con số để chứng minh và trả lời câu hỏi» | Chờ xác nhận | Codex chạy 600 episode trong môi trường Python mới và lưu [bảng số liệu theo seed](../../labs/lab1_rl_foundations/experiments/random_baseline/results/phase1_summary.json). |

---

## 3. Kiểm chứng và xác nhận cá nhân

Xem [lệnh và bằng chứng xác minh](../../labs/lab1_rl_foundations/docs/progress/LAB1_STATUS.md). Thành viên bổ sung phần tự triển khai, phần chỉnh sửa sau khi nhận kết quả và kiểm tra đã tự thực hiện.
