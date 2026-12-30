# Bộ Câu Hỏi Ôn Tập & Vấn Đáp Theo 3 Phase — Lab 1 (`docs/questions/`)

- **Motivation/Background**: Khi thuyết trình và vấn đáp Lab 1, giảng viên không chỉ hỏi công thức hay con số trong báo cáo mà phần lớn sẽ hỏi thẳng bản chất thuật ngữ, ý nghĩa các thành phần RL và khả năng giải thích kết quả bằng tư duy riêng. Mỗi thành viên cần tự soạn, tự đọc lại và tự đánh dấu những câu hỏi dễ bị cô hỏi nhất trong phần mình phụ trách.
- **Purpose**: Thiết lập không gian độc lập theo 3 phase (`PHASE1`, `PHASE2`, `PHASE3`) bảo đảm bao phủ trọn vẹn **6 mục tiêu bắt buộc của Lab 1**, kèm quy ước tỉ lệ 70/30, ràng buộc cách trả lời ngắn gọn phi kỹ thuật và hệ thống highlight chấm mức độ ưu tiên (`Rate`) cho cả nhóm.
- **Overview Pipeline**: Mỗi thành viên sở hữu đúng 1 file độc lập (không conflict Git) → tự suy nghĩ & viết câu hỏi bao phủ đủ mục tiêu Lab 1 được giao theo chuẩn 70/30 → đọc soát lại & chấm `Rate` + highlight các câu dễ bị cô hỏi nhất → đối chiếu chéo trong nhóm trước buổi vấn đáp.
- **Detailed Plan**: §1 Phân công 3 file độc lập; §2 Ràng buộc bao phủ đủ 6 mục tiêu Lab 1; §3 Tỉ lệ nội dung 70/30; §4 Ràng buộc cách viết & chống định nghĩa vòng vo; §5 Quy ước Highlight & Chấm Rate câu dễ bị cô hỏi nhất; §6 Khung mẫu 1 câu hỏi; §7 Checklist nộp bài đúng rules repo.
- **References**: [REQUIREMENT.md](../REQUIREMENT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [QUESTIONS.md](../QUESTIONS.md), [RL_QA_NOTES.md](../RL_QA_NOTES.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../../../../agents/rules/NAMING_CONVENTION.md), [COMMIT_CONVENTION.md](../../../../agents/rules/COMMIT_CONVENTION.md).
- **Created**: 2026-12-21T14:22:00+07:00
- **Last Updated**: 2026-12-22T09:46:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Phân công 3 file độc lập](#1-phân-công-3-file-độc-lập)
- [2. Ràng buộc bao phủ đủ 6 mục tiêu Lab 1](#2-ràng-buộc-bao-phủ-đủ-6-mục-tiêu-lab-1)
- [3. Tư tưởng & tỉ lệ câu hỏi (70% / 30%)](#3-tư-tưởng--tỉ-lệ-câu-hỏi-70--30)
- [4. Ràng buộc bắt buộc khi viết câu trả lời](#4-ràng-buộc-bắt-buộc-khi-viết-câu-trả-lời)
- [5. Đọc soát, Highlight & Chấm Rate câu dễ bị cô hỏi nhất](#5-đọc-soát-highlight--chấm-rate-câu-dễ-bị-cô-hỏi-nhất)
- [6. Mẫu 1 câu hỏi chuẩn](#6-mẫu-1-câu-hỏi-chuẩn)
- [7. Quy trình nộp bài đúng rules repo](#7-quy-trình-nộp-bài-đúng-rules-repo)

---

## 1. Phân công 3 file độc lập

Mỗi thành viên chỉ chỉnh sửa **đúng 1 file của mình** để làm song song mà không bị xung đột Git (gợi ý **8–10 câu / file**):

| File | Phạm vi theo [REQUIREMENT.md](../REQUIREMENT.md) | Phụ trách | Trạng thái |
| :--- | :--- | :--- | :---: |
| [PHASE1_QUESTIONS.md](PHASE1_QUESTIONS.md) | Mục 1–3: Agent–Environment, Gymnasium, State/Action/Reward/Episode, Random Agent | Thành viên 1 *(Nhật / Thanh)* | `DRAFT` |
| [PHASE2_QUESTIONS.md](PHASE2_QUESTIONS.md) | Mục 4.1–4.3: Mô hình hóa MDP `(S, A, P, R, γ)`, Rời rạc hóa (bins), Model từ Samples | Thành viên 2 *(Thanh / Nhật)* | `DRAFT` |
| [PHASE3_QUESTIONS.md](PHASE3_QUESTIONS.md) | Mục 4.4–4.5 & Mục 5: Dynamic Programming trên MDP rời rạc (VI vs PI), DP vs Random, Giới hạn DP | Huy | `ACTIVE` |

*(Tài liệu tham khảo nền có sẵn trong nhóm: [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [QUESTIONS.md](../QUESTIONS.md), [RL_QA_NOTES.md](../RL_QA_NOTES.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md).)*

---

## 2. Ràng buộc bao phủ đủ 6 mục tiêu Lab 1

Tổng hợp 3 file câu hỏi **bắt buộc phải bao phủ trọn vẹn cả 6 mục tiêu** trong [REQUIREMENT.md](../REQUIREMENT.md) — không được bỏ sót ý nào:

| # | Mục tiêu bắt buộc (theo `REQUIREMENT.md`) | File phụ trách | Trọng tâm hỏi *(đúng chất RL, không sa vào code)* |
| :-: | :--- | :---: | :--- |
| 1 | **Hiểu mô hình Agent–Environment** | `PHASE1` | Bản chất vòng lặp tương tác 2 chiều giữa chủ thể ra quyết định và môi trường phản hồi. |
| 2 | **Làm việc với thư viện Gymnasium** | `PHASE1` | Vai trò chuẩn hóa môi trường mô phỏng (không gian trạng thái/hành động, phần thưởng, cờ dừng `terminated`/`truncated`) — **không** hỏi thuộc cú pháp code. |
| 3 | **Phân tích State – Action – Reward – Episode** | `PHASE1` | Ý nghĩa, kiểu dữ liệu (liên tục/rời rạc), cơ chế thưởng và điều kiện kết thúc ván trên CartPole & MountainCar. |
| 4 | **Xây dựng Random Agent** | `PHASE1` | Bản chất chọn hành động ngẫu nhiên đều và lý do phải có Random Agent làm mốc chuẩn (baseline) đánh giá. |
| 5 | **Hiểu cách mô hình hóa bài toán thành MDP** | `PHASE2` | Chuyển bài toán thực thành bộ 5 `(S, A, P, R, γ)`, tính chất Markov, rời rạc hóa (bins) và ước lượng model từ samples. |
| 6 | **Áp dụng Dynamic Programming trên MDP rời rạc** | `PHASE3` | Cách giải tối ưu bằng Value Iteration / Policy Iteration trên MDP rời rạc, đối chiếu DP vs Random và nhận diện giới hạn mở rộng. |

---

## 3. Tư tưởng & tỉ lệ câu hỏi (70% / 30%)

Giảng viên hỏi vấn đáp **không** chỉ xoay quanh việc đọc lại số liệu hay cấu hình, mà đánh giá xem sinh viên có thật sự hiểu RL hay không:

- **70% — Câu hỏi nền tảng, rõ ràng (6–7 câu / file):** Biến này là gì, thuật ngữ này mang ý nghĩa gì trong RL, sự khác nhau giữa hai khái niệm quen thuộc *(những thứ nhìn slide/bài giảng phải hiểu ngay, không cần thuộc code)*.
- **30% — Câu hỏi nâng cao gắn báo cáo (2–3 câu / file):** Các câu *"vì sao con số trong báo cáo lại ra như vậy?"*, trực giác đằng sau hiện tượng hoặc trade-off toán học trừu tượng.

---

## 4. Ràng buộc bắt buộc khi viết câu trả lời

1. **Cấm nói vòng vo ("con gà là con gà"):**
   - ❌ *Sai:* "Reward là phần thưởng mà agent nhận được." / "Policy là chính sách chọn hành động."
   - ✅ *Đúng:* Phải mô tả **bản chất + vai trò thực tế** — giống như giải thích "con gà là loài gia cầm có lông vũ, có mào, nuôi lấy trứng/thịt". Ví dụ: *"Reward là tín hiệu điểm cộng/trừ môi trường chấm ngay sau mỗi bước để dẫn hướng hành vi — ở CartPole giữ gậy đứng được +1 nên agent bị thúc đẩy trụ càng lâu càng tốt."*
2. **Ngắn gọn, dễ đọc — CẤM tường chữ (No Wall of Text):**
   - Mỗi câu trả lời chỉ dài **2–4 dòng** (1 câu chốt bản chất + 1 câu ví dụ/con số trực giác từ Lab 1).
3. **KHÔNG nhắc code hay chi tiết kỹ thuật lập trình:**
   - Không viết tên hàm, tên biến Python, tên file `.py` hay tên thư viện tính toán (`numpy`, `csr_matrix`, `psutil`, `TimeLimit wrapper`...). Riêng với mục tiêu **Gymnasium**, chỉ giải thích **vai trò & cơ chế chuẩn hóa môi trường RL**, không đọc thuộc cú pháp code. Tập trung 100% vào **kiến thức RL học được** *(phần chỉ vị trí code đã có riêng trong walkthrough notebook)*.
4. **Bắt buộc bao phủ đủ các mục tiêu Lab 1 được phân công ở §2:**
   - Trước khi chốt file, kiểm tra lại từng mục tiêu được giao để chắc chắn mỗi mục tiêu đều có ít nhất 1 câu hỏi trả lời trúng bản chất.

---

## 5. Đọc soát, Highlight & Chấm Rate câu dễ bị cô hỏi nhất

Sau khi viết xong tất cả câu hỏi, **bắt buộc đọc lại toàn bộ file** (và đọc chéo file của thành viên khác nếu có thể) để **đánh giá mức độ dễ bị giảng viên hỏi nhất (`Rate`)** và **tô nổi bật (highlight)** những câu trọng tâm nhất:

| Mức Rate | Nhãn gắn trên tiêu đề câu | Ý nghĩa |
| :---: | :--- | :--- |
| **`★★★`** | `` `[★★★ RATE CAO NHẤT]` `` | **Gần như chắc chắn cô sẽ hỏi** — câu xương sống của phase, cả nhóm phải thuộc làu. |
| **`★★☆`** | `` `[★★☆ DỄ BỊ HỎI]` `` | Cô hay hỏi xoáy thêm để kiểm tra xem có thật sự hiểu sâu không. |
| **`★☆☆`** | `` `[★☆☆ DỰ PHÒNG]` `` | Câu mở rộng giúp ghi điểm cộng nếu cô hỏi nâng cao. |

**Cách highlight bắt buộc trong mỗi file:**
1. Gom **Top 3 câu `★★★`** lên **Bảng Top câu hỏi ưu tiên** ngay đầu file.
2. Với các câu **`★★★`**, bọc phần chốt ngắn bằng khối nổi bật `> [!IMPORTANT]` để nhìn lướt là thấy ngay.
3. Ghi rõ **1 câu lý do ngắn** vì sao bạn đánh giá câu đó là `★★★` (dễ bị cô hỏi nhất).

---

## 6. Mẫu 1 câu hỏi chuẩn

```markdown
### Q1. `[★★★ RATE CAO NHẤT]` <Câu hỏi ngắn gọn 1 dòng?>
> [!IMPORTANT]
> - **Bản chất:** <1–2 câu giải thích rõ bản chất & vai trò, không lặp lại từ khóa câu hỏi, không nhắc code>.
> - **Liên hệ Lab 1:** <1 câu gắn với CartPole / MountainCar hoặc con số trực giác>.
> - **Vì sao dễ bị cô hỏi:** <1 câu ngắn giải thích lý do chấm ★★★>.
```

*(Với câu `★★☆` hoặc `★☆☆`, viết gọn bằng 2 gạch đầu dòng `- **Bản chất:**` và `- **Liên hệ Lab 1:**`, không cần hộp `> [!IMPORTANT]` để giữ điểm nhấn nổi bật cho các câu `★★★`.)*

---

## 7. Quy trình nộp bài đúng rules repo

- [ ] Bao phủ đủ các mục tiêu Lab 1 được giao cho phase của mình ở §2.
- [ ] Đủ 7-field header và cập nhật `Last Updated` theo ISO 8601 (`+07:00`) trong file của mình ([MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md)).
- [ ] Đổi `[STATUS: DRAFT]` → `[STATUS: ACTIVE]` khi đã hoàn thành và tự soát xong.
- [ ] Commit theo [COMMIT_CONVENTION.md](../../../../agents/rules/COMMIT_CONVENTION.md), ví dụ:
  `docs(lab1): add Phase 1 oral Q&A questions` kèm trailer `Companion-Doc: labs/lab1_rl_foundations/docs/questions/PHASE1_QUESTIONS.md`.
- [ ] Cập nhật nhật ký AI–Human cá nhân tại [docs/AI-Human-logs/](../../../../docs/AI-Human-logs/README.md) nếu có dùng AI gợi ý hoặc rà soát.
