# Lab 1 · Phase 3 — Bộ Câu Hỏi Vấn Đáp (`PHASE3_QUESTIONS.md`)

- **Motivation/Background**: Tổng hợp bộ câu hỏi ngắn gọn cho Phase 3 (Mục 4.4–4.5 & Mục 5: Dynamic Programming — Value Iteration vs Policy Iteration, so sánh DP với Random Agent và bản chất/giới hạn của Model-Based DP) theo ngôn ngữ trực quan, dễ trả lời trực tiếp khi vấn đáp.
- **Purpose**: Xây dựng 8–10 câu hỏi–đáp ngắn gọn (70% nền tảng DP/RL, 30% suy luận sâu từ số liệu Phase 3), có đọc soát và highlight đánh giá các câu dễ bị giảng viên hỏi nhất.
- **Overview Pipeline**: Đọc [PHASE3_REPORT.md](../PHASE3_REPORT.md), [FINAL_REPORT.md](../FINAL_REPORT.md) & [QUESTIONS.md](../QUESTIONS.md) → tự viết/chọn lọc câu hỏi theo quy ước [questions/README.md](README.md) → đọc lại, chấm `Rate` và highlight Top 3 câu dễ bị cô hỏi nhất.
- **Detailed Plan**: Ràng buộc mục tiêu Phase 3 · Top câu hỏi ưu tiên (`★★★`) · Phần 1 (70% Nền tảng Dynamic Programming) · Phần 2 (30% Phản biện & số liệu Phase 3) · Checklist tự kiểm.
- **References**: [questions/README.md](README.md), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE3_REPORT.md](../PHASE3_REPORT.md), [FINAL_REPORT.md](../FINAL_REPORT.md), [QUESTIONS.md](../QUESTIONS.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:22:00+07:00
- **Last Updated**: 2026-12-21T14:30:16+07:00

`[STATUS: DRAFT]` · **Người phụ trách:** `Huy`

---

## Ràng buộc mục tiêu Lab 1 bắt buộc bao phủ (Phase 3)

Bộ câu hỏi trong file này **phải phủ trúng mục tiêu** sau từ [REQUIREMENT.md](../REQUIREMENT.md) *(giải thích bằng tư duy RL, không sa vào cú pháp code)*:

- **Áp dụng Dynamic Programming trên MDP rời rạc** *(áp dụng Value Iteration & Policy Iteration trên MDP đã rời rạc hóa, so sánh DP vs Random Agent và hiểu rõ giới hạn của DP)*

---

## Top câu hỏi ưu tiên — Dễ bị cô hỏi nhất (`★★★`)

*(Sau khi viết & đọc lại toàn bộ câu bên dưới, chọn ra 3 câu bạn đánh giá khả năng bị cô hỏi cao nhất điền vào bảng này.)*

| Hạng | Câu hỏi | Rate | Lý do cô dễ hỏi nhất |
| :-: | :--- | :---: | :--- |
| 1 | `Q1 — Planning (DP) khác gì với Learning (học từ tương tác)?` *(mẫu)* | `★★★` | Câu cốt lõi kiểm tra có hiểu bản chất thuật toán Phase 3 hay không |
| 2 | `<Chọn câu rate cao thứ 2>` | `★★★` | `<1 câu ngắn>` |
| 3 | `<Chọn câu rate cao thứ 3>` | `★★★` | `<1 câu ngắn>` |

---

## Phần 1 — Kiến thức nền tảng Dynamic Programming (70% · gợi ý 6–7 câu)

*(Gợi ý hướng hỏi: Planning khác Learning thế nào? Hàm giá trị $V(s)$ khác $Q(s,a)$ ở đâu? Phương trình Bellman nói lên ý tưởng gì? Value Iteration khác Policy Iteration ở bước nào? Vì sao DP không có đường học theo episode? DP có bắt buộc cần môi trường ảo không?)*

### Q1. `[★★★ RATE CAO NHẤT]` Planning (DP) khác gì với Learning (học từ tương tác)? *(Câu mẫu — có thể chỉnh sửa)*
> [!IMPORTANT]
> - **Bản chất:** **Planning** là ngồi tính toán chiến lược tối ưu hoàn toàn trên "bản đồ môi trường" đã biết trước mà không cần chơi thử thêm; còn **Learning** là vừa chơi trực tiếp trên môi trường thật vừa rút kinh nghiệm sửa dần cách chơi.
> - **Liên hệ Lab 1:** Phase 3 giải VI/PI là Planning thuần túy trên bảng xác suất của Phase 2, nên nó không có đường học theo số ván chơi mà chỉ có đường hội tụ sai số qua từng lượt tính.
> - **Vì sao dễ bị cô hỏi:** Cô rất hay hỏi "đường learning curve của VI/PI đâu?" để kiểm tra sinh viên có hiểu DP không chơi trên môi trường thật lúc giải hay không.

### Q2. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về V(s) vs Q(s, a)>`
- **Bản chất:** `<1–2 câu giải thích rõ, không nói vòng vo, không nhắc code>`
- **Liên hệ Lab 1:** `<1 câu gắn với CartPole>`

### Q3. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về tư tưởng phương trình Bellman>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q4. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về sự khác nhau giữa Value Iteration và Policy Iteration>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q5. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về tiêu chí dừng hội tụ & tính chất co>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q6. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về ưu & nhược điểm cốt lõi của Model-Based DP>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Phần 2 — Suy luận sâu gắn số liệu báo cáo Phase 3 (30% · gợi ý 2–3 câu)

*(Gợi ý hướng hỏi: Vì sao PI chỉ cần 8 vòng ngoài còn VI cần 969 vòng nhưng giải trực tiếp lại chậm và nặng nhất? Vì sao tăng lên 14 bins điểm chơi thật lại không tăng (329 → 325) và có 22% ô ảo đạt điểm trần 100? Vì sao DP giữ gậy 0/100 ván đổ mà vẫn dừng sớm trước bước 500?)*

### Q7. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về nghịch lý tốc độ VI vs PI trong báo cáo>`
- **Bản chất:** `<1–2 câu giải thích nguyên nhân cốt lõi bằng kiến thức RL/toán>`
- **Liên hệ Lab 1:** `<1 câu neo vào con số 0.905s vs 1.015s vs 10.1s / 120.2s>`

### Q8. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về giới hạn hiệu năng thật (329 vs 500) hoặc ảo tưởng ở 14 bins>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q9. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về giới hạn 100,000 trạng thái & môi trường liên tục>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Checklist tự kiểm trước khi đổi sang `[STATUS: ACTIVE]`

- [ ] Bao phủ đúng mục tiêu bắt buộc của Phase 3: **Áp dụng Dynamic Programming trên MDP rời rạc**.
- [ ] Đủ tỉ lệ ~70% câu nền tảng / ~30% câu gắn số liệu báo cáo.
- [ ] Mỗi câu trả lời ngắn 2–4 dòng, không có wall of text.
- [ ] Không có định nghĩa vòng vo kiểu "con gà là con gà".
- [ ] Không nhắc cú pháp code, tên hàm hay chi tiết kỹ thuật lập trình.
- [ ] Đã đọc soát lại toàn bộ, chấm `Rate` từng câu và highlight Top 3 câu `★★★` lên đầu file.
