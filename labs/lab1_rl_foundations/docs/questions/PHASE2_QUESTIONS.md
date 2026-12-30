# Lab 1 · Phase 2 — Bộ Câu Hỏi Vấn Đáp (`PHASE2_QUESTIONS.md`)

- **Motivation/Background**: Tổng hợp bộ câu hỏi ngắn gọn theo góc nhìn sinh viên cho Phase 2 (Mục 4.1–4.3: mô hình hóa MDP, rời rạc hóa trạng thái thành bins, ước lượng Model-Based MDP từ samples) để nắm chắc tư duy RL thay vì thuộc lòng code.
- **Purpose**: Xây dựng 8–10 câu hỏi–đáp ngắn gọn (70% nền tảng RL/MDP, 30% suy luận số liệu & trade-off báo cáo Phase 2), có đọc soát và highlight đánh giá các câu dễ bị giảng viên hỏi nhất.
- **Overview Pipeline**: Đọc [PHASE2_REPORT.md](../phases/PHASE2_REPORT.md) & [FINAL_REPORT.md](../reports/FINAL_REPORT.md) → tự viết câu hỏi/trả lời theo quy ước [questions/README.md](README.md) → đọc lại, chấm `Rate` và highlight Top 3 câu dễ bị cô hỏi nhất.
- **Detailed Plan**: Ràng buộc mục tiêu Phase 2 · Top câu hỏi ưu tiên (`★★★`) · Phần 1 (70% Nền tảng MDP & Rời rạc hóa) · Phần 2 (30% Hiểu sâu số liệu & trade-off Phase 2) · Checklist tự kiểm.
- **References**: [questions/README.md](README.md), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE2_REPORT.md](../phases/PHASE2_REPORT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [RL_QA_NOTES.md](../RL_QA_NOTES.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:22:00+07:00
- **Last Updated**: 2026-12-21T14:30:16+07:00

`[STATUS: DRAFT]` · **Người phụ trách:** `<Điền tên thành viên Phase 2>`

---

## Ràng buộc mục tiêu Lab 1 bắt buộc bao phủ (Phase 2)

Bộ câu hỏi trong file này **phải phủ trúng mục tiêu** sau từ [REQUIREMENT.md](../REQUIREMENT.md) *(giải thích bằng tư duy RL, không sa vào cú pháp code)*:

- **Hiểu cách mô hình hóa bài toán thành MDP** *(chuyển bài toán CartPole thành bộ 5 `(S, A, P, R, γ)`, tính chất Markov, rời rạc hóa trạng thái thành bins và ước lượng Model từ samples)*

---

## Top câu hỏi ưu tiên — Dễ bị cô hỏi nhất (`★★★`)

*(Sau khi viết & đọc lại toàn bộ câu bên dưới, chọn ra 3 câu bạn đánh giá khả năng bị cô hỏi cao nhất điền vào bảng này.)*

| Hạng | Câu hỏi | Rate | Lý do cô dễ hỏi nhất |
| :-: | :--- | :---: | :--- |
| 1 | `Q1 — "Model" trong Model-Based RL là gì, có phải Agent không?` *(mẫu)* | `★★★` | Rất dễ bị nhầm với từ "model" bên Deep Learning |
| 2 | `<Chọn câu rate cao thứ 2>` | `★★★` | `<1 câu ngắn>` |
| 3 | `<Chọn câu rate cao thứ 3>` | `★★★` | `<1 câu ngắn>` |

---

## Phần 1 — Kiến thức nền tảng MDP & Rời rạc hóa (70% · gợi ý 6–7 câu)

*(Gợi ý hướng hỏi: MDP gồm 5 thành phần nào và ý nghĩa từng cái? Tính chất Markov nghĩa là gì? Hệ số chiết khấu $\gamma$ dùng để làm gì? Vì sao không áp thẳng DP cho CartPole liên tục? Rời rạc hóa (chia bin) bản chất làm gì? Một `sample` là gì? `Model` trong RL khác gì `Agent`?)*

### Q1. `[★★★ RATE CAO NHẤT]` Trong Model-Based RL, "Model" là gì — có phải là Agent không? *(Câu mẫu — có thể chỉnh sửa)*
> [!IMPORTANT]
> - **Bản chất:** "Model" là bản sao mô phỏng lại **luật vận hành của môi trường** (nếu ở trạng thái này và làm hành động này thì thường sang trạng thái nào, được bao nhiêu điểm) — **không phải Agent** (bộ ra quyết định chọn nút bấm).
> - **Liên hệ Lab 1:** Ở Phase 2, ta thống kê `500,000` bước chuyển để dựng "bản đồ môi trường" này trước, rồi Phase 3 mới dùng nó để tìm ra Agent tối ưu.
> - **Vì sao dễ bị cô hỏi:** Người học từ Deep Learning sang rất hay đánh đồng "model" với "agent", nói nhầm câu này sẽ bị mất điểm hiểu bản chất ngay.

### Q2. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về 5 thành phần MDP / Tính chất Markov>`
- **Bản chất:** `<1–2 câu giải thích rõ, không nói vòng vo, không nhắc code>`
- **Liên hệ Lab 1:** `<1 câu gắn với CartPole>`

### Q3. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về hệ số chiết khấu gamma>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q4. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về xác suất chuyển trạng thái P(s' | s, a)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q5. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về rời rạc hóa (bins) & trạng thái kết thúc TERM>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q6. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về khái niệm Sample & ước lượng tần suất>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Phần 2 — Suy luận sâu gắn số liệu báo cáo Phase 2 (30% · gợi ý 2–3 câu)

*(Gợi ý hướng hỏi: Vì sao vật lý CartPole là tất định nhưng MDP sau khi chia bin lại trở thành xác suất? Vì sao với 500k mẫu thì 10 bins phủ 100% còn tăng lên 18 bins lại gãy tới 81.8% ván mô phỏng? Vì sao phải kiểm định độ chính xác Model trước khi sang Phase 3?)*

### Q7. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về trade-off số bins & lời nguyền số chiều>`
- **Bản chất:** `<1–2 câu giải thích nguyên nhân cốt lõi bằng kiến thức RL>`
- **Liên hệ Lab 1:** `<1 câu neo vào con số thực nghiệm trong PHASE2_REPORT / FINAL_REPORT>`

### Q8. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về sai số gộp ô (aliasing) vs thiếu dữ liệu (unseen)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q9. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi mở rộng (tùy chọn)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Checklist tự kiểm trước khi đổi sang `[STATUS: ACTIVE]`

- [ ] Bao phủ đúng mục tiêu bắt buộc của Phase 2: **Hiểu cách mô hình hóa bài toán thành MDP**.
- [ ] Đủ tỉ lệ ~70% câu nền tảng / ~30% câu gắn số liệu báo cáo.
- [ ] Mỗi câu trả lời ngắn 2–4 dòng, không có wall of text.
- [ ] Không có định nghĩa vòng vo kiểu "con gà là con gà".
- [ ] Không nhắc cú pháp code, tên hàm hay chi tiết kỹ thuật lập trình.
- [ ] Đã đọc soát lại toàn bộ, chấm `Rate` từng câu và highlight Top 3 câu `★★★` lên đầu file.
