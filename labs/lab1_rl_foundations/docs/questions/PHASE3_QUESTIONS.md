# Lab 1 · Phase 3 — Bộ Câu Hỏi Vấn Đáp (`PHASE3_QUESTIONS.md`)

- **Motivation/Background**: Tổng hợp bộ câu hỏi ngắn gọn cho Phase 3 (Mục 4.4–4.5 & Mục 5: Dynamic Programming — Value Iteration vs Policy Iteration, so sánh DP với Random Agent và bản chất/giới hạn của Model-Based DP) theo ngôn ngữ trực quan, dễ trả lời trực tiếp khi vấn đáp.
- **Purpose**: Xây dựng 11 câu hỏi–đáp ngắn gọn (nền tảng DP/RL cơ bản & suy luận sâu từ số liệu Phase 3), đã tự đọc soát, chấm `Rate` và highlight Top 3 câu dễ bị giảng viên hỏi nhất.
- **Overview Pipeline**: Đọc [PHASE3_REPORT.md](../phases/PHASE3_REPORT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md) & [RL_QA_NOTES.md](../RL_QA_NOTES.md) → chọn lọc 7 câu nền tảng + 3 câu số liệu theo quy ước [questions/README.md](README.md) → đọc soát, chấm `Rate` và highlight Top 3 câu `★★★`.
- **Detailed Plan**: Ràng buộc mục tiêu Phase 3 · Top câu hỏi ưu tiên (`★★★`) · Phần 1 (70% Nền tảng Dynamic Programming — 7 câu) · Phần 2 (30% Suy luận gắn số liệu Phase 3 — 3 câu) · Checklist tự kiểm.
- **References**: [questions/README.md](README.md), [REQUIREMENT.md](../REQUIREMENT.md), [PHASE3_REPORT.md](../phases/PHASE3_REPORT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [QUESTIONS.md](../QUESTIONS.md), [LAB1_KNOWLEDGE.md](../LAB1_KNOWLEDGE.md), [RL_QA_NOTES.md](../RL_QA_NOTES.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T14:22:00+07:00
- **Last Updated**: 2026-12-22T10:32:00+07:00

`[STATUS: ACTIVE]` · **Người phụ trách:** `Huy`

---

## Ràng buộc mục tiêu Lab 1 bắt buộc bao phủ (Phase 3)

Bộ câu hỏi trong file này **bao phủ trọn vẹn mục tiêu** sau từ [REQUIREMENT.md](../REQUIREMENT.md) *(giải thích bằng tư duy RL thuần túy, không nhắc cú pháp code)*:

- **Áp dụng Dynamic Programming trên MDP rời rạc** *(Value Iteration, Policy Iteration, so sánh DP vs Random Agent và nhận diện bản chất, giới hạn mở rộng của DP)*

---

## Top câu hỏi ưu tiên — Dễ bị cô hỏi nhất (`★★★`)

| Hạng | Câu hỏi | Rate | Lý do cô dễ hỏi nhất |
| :-: | :--- | :---: | :--- |
| 1 | `Q1 — Model-Based là gì và Planning (DP) khác gì Learning từ tương tác?` | `★★★` | Kiểm tra thẳng xem có hiểu bản chất DP giải trên bản đồ sẵn chứ không chơi thử trực tiếp |
| 2 | `Q2 — Hàm giá trị trạng thái V(s) khác gì với hàm giá trị hành động Q(s, a)?` | `★★★` | Khái niệm nền bắt buộc phải phân biệt rõ trước khi nói đến Bellman hay rút ra chiến lược |
| 3 | `Q4 — Value Iteration và Policy Iteration khác nhau thế nào về cách lặp và lúc dừng?` | `★★★` | Xương sống trực tiếp của Mục 4.4 — rất dễ bị lẫn giữa bước đánh giá lặp và vòng đổi chiến lược |

---

## Phần 1 — Kiến thức nền tảng Dynamic Programming (70% · 7 câu)

### Q1. `[★★★ RATE CAO NHẤT]` Model-Based là gì và Planning (DP) khác gì Learning từ tương tác trực tiếp?
> [!IMPORTANT]
> - **Bản chất:** **Model-Based** là hướng giải dựa vào một "bản đồ quy luật môi trường" cho biết trước nếu ở trạng thái này và làm hành động kia thì khả năng chuyển sang đâu và được bao nhiêu điểm. Dựa trên bản đồ đó, **Planning (DP)** ngồi tính sẵn chiến lược tối ưu mà không cần chơi thử thêm; còn **Learning** (Model-Free) là trực tiếp chơi thật để tự rút kinh nghiệm qua thử và sai.
> - **Liên hệ Lab 1:** Phase 3 giải VI/PI là Planning thuần túy trên bảng xác suất ước lượng của Phase 2, nên nó không có đường học theo số ván chơi mà chỉ có đường hội tụ sai số qua từng lượt tính.
> - **Vì sao dễ bị cô hỏi:** Giảng viên hay hỏi ngược *"đường learning curve của VI/PI đâu?"* để kiểm tra sinh viên có hiểu DP không chơi trên game thật trong lúc giải hay không.

### Q2. `[★★★ RATE CAO NHẤT]` Hàm giá trị trạng thái $V(s)$ khác gì với hàm giá trị hành động $Q(s, a)$?
> [!IMPORTANT]
> - **Bản chất:** $V(s)$ chấm điểm độ tốt của **một tình huống hiện tại** — tức là từ trạng thái đó trở về sau, nếu đi theo chiến lược đang xét thì kỳ vọng gom được tổng bao nhiêu điểm chiết khấu. Còn $Q(s, a)$ chấm điểm độ tốt của **một lựa chọn cụ thể ngay lúc này** — ép thực hiện hành động $a$ tại $s$ rồi từ bước kế tiếp mới đi tiếp theo chiến lược.
> - **Liên hệ Lab 1:** Ở CartPole, biết $V^*(s)$ giúp thấy tình huống thẳng đứng đáng giá gần 80 điểm còn sắp ngã chỉ còn vài điểm; còn so hai số $Q(s, \text{Trái})$ và $Q(s, \text{Phải})$ giúp chọn ngay nút đẩy nào tốt hơn.
> - **Vì sao dễ bị cô hỏi:** Câu phân biệt cơ bản nhất trên slide RL; không phân biệt được $V$ và $Q$ thì không giải thích được cách rút trích hành động tối ưu từ bảng giá trị.

### Q3. `[★★☆ DỄ BỊ HỎI]` Tư tưởng cốt lõi của phương trình Bellman là gì và hệ số chiết khấu $\gamma$ có tác dụng gì?
- **Bản chất:** Phương trình Bellman tách giá trị dài hạn của một trạng thái thành hai phần cộng lại: **điểm thưởng nhận ngay ở bước hiện tại** cộng với **kỳ vọng giá trị của trạng thái kế tiếp** được nhân hệ số chiết khấu $\gamma \in (0, 1)$. Hệ số $\gamma$ quy định mức độ "nhìn xa" — ưu tiên điểm gần hơn điểm xa và giữ cho tổng điểm cộng dồn không bị phình ra vô hạn.
- **Liên hệ Lab 1:** Với CartPole thưởng $+1$ mỗi bước và $\gamma = 0.99$, trần điểm lý thuyết bị chặn đúng ở $1 / (1 - 0.99) = 100$ ngay cả khi giữ gậy đứng mãi.

### Q4. `[★★★ RATE CAO NHẤT]` Value Iteration (VI) và Policy Iteration (PI) khác nhau thế nào về cách lặp và điều kiện dừng?
> [!IMPORTANT]
> - **Bản chất:** **VI** không giữ một chiến lược cố định trong lúc lặp mà ở mỗi lượt quét chọn luôn hành động tốt nhất để nâng thẳng điểm $V(s)$, rồi dừng khi mức thay đổi lớn nhất của $V(s)$ giữa hai lượt liên tiếp nhỏ hơn ngưỡng $\varepsilon$. Ngược lại, **PI** tách thành hai bước xen kẽ — **Policy Evaluation** (giữ nguyên chiến lược để tính đúng điểm $V^\pi$) rồi **Policy Improvement** (đổi sang hành động tốt hơn theo bảng điểm đó) — và dừng ngay khi hai vòng liên tiếp cho ra chiến lược y hệt nhau.
> - **Liên hệ Lab 1:** Trên cùng lưới 10 bins, VI quét 969 lượt mới tụt sai số dưới $10^{-6}$, còn PI chỉ cần 8 lần đổi chiến lược là ổn định hoàn toàn và cả hai cho ra cách chơi trùng khớp 100%.
> - **Vì sao dễ bị cô hỏi:** Đây là câu hỏi trung tâm của Mục 4.4; sinh viên rất hay nhầm giữa điều kiện dừng của VI (sai số bảng giá trị $V$) với điều kiện dừng của PI (chiến lược $\pi$ không đổi).

### Q5. `[★★☆ DỄ BỊ HỎI]` Policy Evaluation (đánh giá chính sách) là gì và vì sao có 2 cách giải khác nhau?
- **Bản chất:** Policy Evaluation là bước cố định sẵn một cách chơi $\pi$ rồi tính xem nếu trung thành với cách chơi đó thì mỗi trạng thái đạt giá trị kỳ vọng $V^\pi(s)$ bằng bao nhiêu. Vì phương trình Bellman khi cố định $\pi$ là một hệ phương trình tuyến tính nên có hai cách giải: **lặp dần** bảng điểm đến khi hội tụ, hoặc **giải thẳng hệ phương trình đại số** một lần ra nghiệm chính xác.
- **Liên hệ Lab 1:** Vì có hai cách giải bước đánh giá này nên bảng so sánh Mục 4.4 có 3 dòng phương pháp (VI, PI đánh giá lặp, PI giải trực tiếp) chạy trên 2 lưới tốt nhất (10 và 14 bins) thành 6 hàng.

### Q6. `[★★☆ DỄ BỊ HỎI]` Bản đồ nhiệt (heatmap) của $V^*$ và đường ranh giới trắng $\pi^*$ cho thấy điều gì?
- **Bản chất:** Bản đồ nhiệt thể hiện giá trị kỳ vọng $V^*$ theo từng trạng thái (màu sáng là vùng an toàn sống lâu, màu tối là vùng nguy hiểm sát lúc thua), còn **đường ranh giới trắng** là đường phân chia quyết định của chiến lược tối ưu — một bên chọn đẩy Trái, bên kia chọn đẩy Phải.
- **Liên hệ Lab 1:** Đường trắng cắt chéo qua tâm góc nghiêng và tốc độ nghiêng chứng minh DP đã tự học đúng quy luật vật lý: gậy nghiêng hoặc đang đổ về bên nào thì đẩy xe theo đúng bên đó để đón lại.

### Q7. `[★☆☆ DỰ PHÒNG]` Ưu điểm và nhược điểm lớn nhất của Model-Based Dynamic Programming là gì?
- **Bản chất:** Ưu điểm lớn nhất là khi đã có bản đồ môi trường đáng tin cậy, thuật toán tìm ra chiến lược tối ưu rất nhanh, ổn định và không phải trả giá bằng hàng nghìn lần thử sai ngoài thực tế. Nhược điểm lớn nhất là phụ thuộc hoàn toàn vào chất lượng mô hình ước lượng (mô hình sai thì quyết định sai theo) và nhanh chóng bế tắc khi không gian trạng thái lớn hoặc liên tục.
- **Liên hệ Lab 1:** Chỉ mất chưa tới 1 giây giải trên mô hình 10 bins, điểm chơi CartPole thật đã nhảy vọt từ 22.3 lên 329.2 (gấp 14.8 lần Random), nhưng vẫn không đạt tuyệt đối 500 do sai số gộp ô.

---

## Phần 2 — Suy luận sâu gắn số liệu báo cáo Phase 3 (30% · 3 câu)

### Q8. `[★★☆ DỄ BỊ HỎI]` Vì sao PI chỉ cần 8 vòng ngoài còn VI cần 969 vòng, nhưng chạy thực tế VI lại nhanh và nhẹ nhất?
- **Bản chất:** Số vòng ngoài không phản ánh trọn vẹn khối lượng tính toán vì mỗi vòng của VI rất nhẹ (chỉ một lượt quét cập nhật), còn mỗi vòng của PI phải làm trọn một đợt đánh giá chính sách rất nặng bên trong. Đặc biệt, khi giải hệ phương trình trực tiếp trên bài toán nhiều chiều, bảng trung gian bị phình dày lên rất mạnh khiến cả thời gian lẫn bộ nhớ tăng đột biến.
- **Liên hệ Lab 1:** Ở 10 bins, VI mất 0.905 giây (126 MB), PI lặp mất 1.015 giây (129 MB), còn PI giải trực tiếp chậm tới 10.1 giây (227 MB) và vọt lên 120.2 giây (516.5 MB) khi tăng lên 14 bins.

### Q9. `[★★☆ DỄ BỊ HỎI]` Vì sao DP giữ gậy 0/100 ván đổ nhưng chỉ 17% ván chạm 500 bước, và tăng lên 14 bins điểm thật lại không tăng?
- **Bản chất:** Một chiến lược có thể kiểm soát rất giỏi biến nguy hiểm ngắn hạn nhưng vẫn thua ở biên dài hạn nếu phần thưởng không phân biệt vị trí đẹp–xấu và lưới chia ô còn thô hoặc dữ liệu thiếu mẫu ở vùng biên. Khi tăng độ mịn mà không tăng dữ liệu tương ứng, một số ô bị ước lượng sai thành vòng lặp sống mãi ảo làm lệch hướng quyết định thật.
- **Liên hệ Lab 1:** Ở 10 bins, cả 83 ván dừng sớm đều do xe trôi chạm biên ngang $\pm 2.4$ (vì mọi vị trí đều thưởng $+1$ như nhau và mỗi ô vị trí rộng $0.48\text{ m}$); lên 14 bins xuất hiện 22% ô đạt trần ảo 100 khiến điểm chơi thật giảm nhẹ từ 329.2 xuống 325.3.

### Q10. `[★☆☆ DỰ PHÒNG]` Vì sao DP dạng bảng không còn khả thi ở 100,000 trạng thái (18 bins) hay môi trường liên tục?
- **Bản chất:** Khi ép chia đều một không gian liên tục nhiều chiều thành từng ô nhỏ, tổng số trạng thái bùng nổ theo lũy thừa của số chiều (*lời nguyền số chiều*), kéo theo hai nút thắt cùng lúc: tài nguyên tính toán quá tải và nghiêm trọng hơn là dữ liệu bị pha loãng quá mỏng khiến phần lớn ô bị trống hoặc ước lượng nhiễu.
- **Liên hệ Lab 1:** Với 500,000 mẫu trên lưới 18 bins (104,976 ô), trung bình mỗi cặp chỉ còn 2.4 mẫu làm 81.8% ván mô phỏng gãy do gặp ô trống; muốn phủ kín phải thu tới hơn 5.2 triệu mẫu nên thực tế phải chuyển sang xấp xỉ hàm thay vì lưu bảng.

### Q11. `[★☆☆ DỰ PHÒNG]` Làm sao để tối ưu luôn cả vị trí $x$ và vận tốc $v$ của xe (không chỉ giữ gậy đứng)?
- **Bản chất:** Do thưởng gốc $+1$ bằng nhau ở mọi vị trí và lưới chia đều ở $(x, v)$ còn thô, DP tập trung chống đổ gậy nên xe dễ trôi chạm biên. Để tối ưu cả vị trí lẫn vận tốc xe, có 4 hướng: **(1)** chia bin không đều (nén mịn quanh $v \approx 0$ và gần biên $x$), **(2)** dùng thưởng dẫn hướng (*reward shaping*) phạt nhẹ khi xe xa tâm hoặc chạy nhanh lúc lập kế hoạch (khi chấm điểm thật vẫn dùng $+1$ gốc), **(3)** thu thêm mẫu tập trung dọc quỹ đạo chơi thật quanh vùng biên, hoặc **(4)** dùng xấp xỉ hàm liên tục thay vì chia ô.
- **Liên hệ Lab 1:** Ở CartPole 10 bins, $0/100$ ván đổ gậy nhưng $83$ ván dừng vì $|x| \ge 2.4$ (mỗi ô $x$ rộng $0.48\text{ m}$); xem phân tích chi tiết thêm tại [RL_QA_NOTES.md §Q8](../RL_QA_NOTES.md#q8-làm-sao-để-tối-ưu-luôn-cả-vị-trí-x-và-vận-tốc-v-của-xe-cartpole).

---

## Checklist tự kiểm trước khi đổi sang `[STATUS: ACTIVE]`

- [x] Bao phủ đúng mục tiêu bắt buộc của Phase 3: **Áp dụng Dynamic Programming trên MDP rời rạc**.
- [x] Đủ tỉ lệ ~70% câu nền tảng (7 câu) / ~30% câu gắn số liệu báo cáo (3 câu).
- [x] Mỗi câu trả lời ngắn 2–4 dòng, không có wall of text.
- [x] Không có định nghĩa vòng vo kiểu "con gà là con gà".
- [x] Không nhắc cú pháp code, tên hàm hay chi tiết kỹ thuật lập trình.
- [x] Đã đọc soát lại toàn bộ, chấm `Rate` từng câu và highlight Top 3 câu `★★★` lên đầu file.
