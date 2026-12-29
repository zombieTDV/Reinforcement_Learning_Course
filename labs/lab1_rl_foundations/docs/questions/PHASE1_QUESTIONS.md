# Lab 1 · Phase 1 — Bộ Câu Hỏi Vấn Đáp (`PHASE1_QUESTIONS.md`)

- **Motivation/Background**: Tổng hợp bộ câu hỏi ngắn gọn theo góc nhìn sinh viên cho Phase 1 (Mục 1–3: mô hình Agent–Environment, khảo sát `CartPole-v1` & `MountainCar-v0`, Random Agent) để ôn vấn đáp thực chất mà không học vẹt code.
- **Purpose**: Xây dựng 8–10 câu hỏi–đáp ngắn gọn (70% nền tảng RL, 30% suy luận số liệu báo cáo Phase 1), có đọc soát và highlight đánh giá các câu dễ bị giảng viên hỏi nhất.
- **Overview Pipeline**: Đọc [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md) & [FINAL_REPORT.md](../reports/FINAL_REPORT.md) → tự viết câu hỏi/trả lời theo quy ước [questions/README.md](README.md) → đọc lại, chấm `Rate` và highlight Top 3 câu dễ bị cô hỏi nhất.
- **Detailed Plan**: Ràng buộc mục tiêu Phase 1 · Top câu hỏi ưu tiên (`★★★`) · Phần 1 (70% Nền tảng RL) · Phần 2 (30% Hiểu sâu số liệu Phase 1) · Checklist tự kiểm.
- **References**: [questions/README.md](README.md), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE1_REPORT.md](../phases/PHASE1_REPORT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:22:00+07:00
- **Last Updated**: 2026-12-21T14:30:16+07:00

`[STATUS: DRAFT]` · **Người phụ trách:** `<Điền tên thành viên Phase 1>`

---

## Ràng buộc mục tiêu Lab 1 bắt buộc bao phủ (Phase 1)

Bộ câu hỏi trong file này **phải phủ đủ cả 4 mục tiêu** sau từ [REQUIREMENT.md](../REQUIREMENT.md) *(giải thích bằng tư duy RL, không sa vào cú pháp code)*:

- **Hiểu mô hình Agent–Environment**
- **Làm việc với thư viện Gymnasium** *(tập trung vai trò & cơ chế chuẩn hóa môi trường tương tác, không hỏi thuộc hàm code)*
- **Phân tích State – Action – Reward – Episode**
- **Xây dựng Random Agent** *(bản chất chọn ngẫu nhiên & vai trò mốc chuẩn baseline)*

---

## Top câu hỏi ưu tiên — Dễ bị cô hỏi nhất (`★★★`)

*(Sau khi viết & đọc lại toàn bộ câu bên dưới, chọn ra 3 câu bạn đánh giá khả năng bị cô hỏi cao nhất điền vào bảng này.)*

| Hạng | Câu hỏi | Rate | Lý do cô dễ hỏi nhất |
| :-: | :--- | :---: | :--- |
| 1 | `Q1 — Phân biệt terminated và truncated?` *(mẫu)* | `★★★` | Rất hay bị nhầm "500 reward" với "500 bước" |
| 2 | `<Chọn câu rate cao thứ 2>` | `★★★` | `<1 câu ngắn>` |
| 3 | `<Chọn câu rate cao thứ 3>` | `★★★` | `<1 câu ngắn>` |

---

## Phần 1 — Kiến thức nền tảng RL (70% · gợi ý 6–7 câu)

*(Gợi ý hướng hỏi phủ đủ 4 mục tiêu: Mô hình Agent–Environment vận hành ra sao? Gymnasium đóng vai trò gì trong thực hành RL? Phân tích State, Action, Reward, Episode và State liên tục vs rời rạc trên CartPole & MountainCar; `terminated` vs `truncated`; Random Agent hoạt động thế nào và vì sao cần xây dựng nó?)*

### Q1. `[★★★ RATE CAO NHẤT]` `terminated` và `truncated` khác nhau ở điểm nào? *(Câu mẫu — có thể chỉnh sửa)*
> [!IMPORTANT]
> - **Bản chất:** `terminated` là ván chơi kết thúc tự nhiên theo luật thắng/thua của bài toán, còn `truncated` là ván bị trọng tài cắt ngang vì đã hết giới hạn thời gian dù chưa thắng hay thua.
> - **Liên hệ Lab 1:** Ở CartPole, gậy nghiêng quá `±12°` hay xe vượt `±2.4` là `terminated`; giữ vững được tới đủ `500` bước là `truncated` (không phải vì đạt 500 điểm thưởng).
> - **Vì sao dễ bị cô hỏi:** Hai cờ này quyết định trực tiếp cách tính giá trị tương lai trong RL và sinh viên rất hay nhầm lẫn.

### Q2. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về mô hình Agent–Environment>`
- **Bản chất:** `<1–2 câu giải thích rõ, không nói vòng vo, không nhắc code>`
- **Liên hệ Lab 1:** `<1 câu gắn với CartPole / MountainCar>`

### Q3. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về vai trò của thư viện Gymnasium (mức khái niệm, không code)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q4. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về State / Action (liên tục vs rời rạc)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q5. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về Reward / Episode>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q6. `[<★★★ | ★★☆ | ★☆☆>]` `<Tự đặt câu hỏi ngắn về Random Agent & vai trò baseline>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Phần 2 — Suy luận sâu gắn số liệu báo cáo Phase 1 (30% · gợi ý 2–3 câu)

*(Gợi ý hướng hỏi: Vì sao Random MountainCar luôn nhận đúng `-200` cả 200 ván? Vì sao điểm trung bình Random CartPole dao động lớn và không tăng theo số ván? Khác biệt giữa thưởng dày đặc ở CartPole và thưởng thưa/phạt thời gian ở MountainCar ảnh hưởng gì tới việc học?)*

### Q7. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về số liệu báo cáo Phase 1>`
- **Bản chất:** `<1–2 câu giải thích nguyên nhân cốt lõi bằng kiến thức RL>`
- **Liên hệ Lab 1:** `<1 câu neo vào con số thực nghiệm trong PHASE1_REPORT / FINAL_REPORT>`

### Q8. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi về bản chất học tập / hội tụ của Random Agent>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

### Q9. `[<★★★ | ★★☆ | ★☆☆>]` `<Câu hỏi mở rộng (tùy chọn)>`
- **Bản chất:** `<...>`
- **Liên hệ Lab 1:** `<...>`

---

## Checklist tự kiểm trước khi đổi sang `[STATUS: ACTIVE]`

- [ ] Bao phủ đủ cả 4 mục tiêu bắt buộc của Phase 1: Agent–Environment, Gymnasium (khái niệm), State–Action–Reward–Episode, và Random Agent.
- [ ] Đủ tỉ lệ ~70% câu nền tảng / ~30% câu gắn số liệu báo cáo.
- [ ] Mỗi câu trả lời ngắn 2–4 dòng, không có wall of text.
- [ ] Không có định nghĩa vòng vo kiểu "con gà là con gà".
- [ ] Không nhắc cú pháp code, tên hàm hay chi tiết kỹ thuật lập trình.
- [ ] Đã đọc soát lại toàn bộ, chấm `Rate` từng câu và highlight Top 3 câu `★★★` lên đầu file.
