# Lab 1 · Tổng hợp Câu hỏi Thắc mắc & Vấn đáp Phản biện (`QUESTIONS.md`)

- **Motivation/Background**: Trong quá trình thực hành Lab 1 và chuẩn bị vấn đáp cuối buổi với giảng viên, sinh viên thường gặp các câu hỏi sâu về rời rạc hóa biên vô hạn (`±inf`), phân biệt `terminated`/`truncated`, cơ chế sweep của DP, hiện tượng LU fill-in, và sai số mô hình.
- **Purpose**: Tổng hợp ngắn gọn, dễ hiểu 12 câu hỏi & câu trả lời cốt lõi gắn chặt với số liệu thực nghiệm Lab 1 (Mục 1–5) để hỗ trợ ôn tập và phản biện.
- **Overview Pipeline**: Rút ra trực tiếp từ kết quả kiểm chứng Phase 1 ([PHASE1_REPORT.md](phases/PHASE1_REPORT.md)), Phase 2 ([PHASE2_REPORT.md](phases/PHASE2_REPORT.md)) và Phase 3 ([PHASE3_REPORT.md](phases/PHASE3_REPORT.md)).
- **Detailed Plan**: Phần A (Q1–Q5: thắc mắc thực hành cốt lõi trong Lab 1); Phần B (Q6–Q12: câu hỏi phản biện giảng viên thường hỏi về kết quả Lab 1).
- **References**: [REQUIREMENT.md](REQUIREMENT.md), [FINAL_REPORT.md](reports/FINAL_REPORT.md), [PHASE1_REPORT.md](phases/PHASE1_REPORT.md), [PHASE2_REPORT.md](phases/PHASE2_REPORT.md), [PHASE3_REPORT.md](phases/PHASE3_REPORT.md), [model_audit.py](../legacy/model_audit.py), [convergence.png](../experiments/phase3_dp/plots/nb_10/convergence.png), [MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T10:50:00+07:00
- **Last Updated**: 2026-12-21T10:50:00+07:00

`[STATUS: ACTIVE]`

---

> **Đề bài:** [`REQUIREMENT.md`](REQUIREMENT.md) · **Báo cáo tổng hợp:** [`FINAL_REPORT.md`](reports/FINAL_REPORT.md) · **Báo cáo trực quan:** [`FINAL_REPORT_SLIDE.html`](presentation/FINAL_REPORT_SLIDE.html)
> File này chỉ tổng hợp **các thắc mắc thực tế trong quá trình làm Lab 1** và **các câu hỏi phản biện giảng viên thường hỏi khi chấm/vấn đáp Lab 1**, viết ngắn gọn, dễ hiểu, bám sát số liệu thật của bài.

---

## Phần A — Các câu hỏi thực tế trong quá trình làm Lab 1

### Q1. Không gian trạng thái có vận tốc `v` và tốc độ góc `ω` chạy từ `-inf` đến `+inf` thì làm sao rời rạc hóa (chia bins)?
- **Vấn đề:** Không thể chia đều đoạn `(-∞, +∞)` thành `10` ô bằng nhau được (mỗi ô sẽ rộng vô cùng).
- **Cách xử lý trong Lab 1 ([`model_audit.py`](../legacy/model_audit.py)):** **Cắt biên hữu hạn (clipping / truncation)** trước khi chia bin:
  1. Quan sát động lực học thật của `CartPole-v1`: dù Gymnasium khai báo giới hạn lý thuyết là `±inf`, nhưng trước khi xe kịp đi quá biên `|x| > 2.4` hay gậy kịp đổ `|θ| > 12°`, vận tốc xe `v` và tốc độ nghiêng `ω` gần như luôn nằm gọn trong khoảng **`[-3.0, +3.0]`**.
  2. Ta chọn hộp giới hạn thực tế: `x ∈ [-2.4, 2.4]`, **`v ∈ [-3.0, 3.0]`**, `θ ∈ [-12°, 12°]`, **`ω ∈ [-3.0, 3.0]`**, rồi chia đều mỗi khoảng thành `NB` bins (ví dụ `NB = 10` → mỗi bin vận tốc rộng `0.6`).
  3. **Khi chạy thật gặp giá trị vượt ngoài `±3.0` (ví dụ `v = +4.5` hay `-5.0`):** ta **ép (clip)** nó về rìa `[-3.0, +3.0]` nên nó tự rơi vào **bin biên ngoài cùng** (`bin 0` hoặc `bin NB - 1`), không bao giờ gây lỗi chỉ số.
- **Lưu ý ăn điểm nếu cô hỏi thêm *"chọn ±3.0 dựa vào đâu?"*:**
  - Nếu cắt **quá hẹp** (ví dụ `±0.5`): rất nhiều trạng thái tốc độ cao bị dồn chung vào 2 bin biên → mất phân biệt tốc độ.
  - Nếu cắt **quá rộng** (ví dụ `±50`): hầu hết bước chơi thật đều rơi vào đúng 1–2 bin ở giữa → lãng phí hết các bin còn lại, làm lưới bị thô.
  - Chọn **`±3.0`** vừa bao phủ vùng hoạt động thật, vừa giữ độ mịn tốt quanh vùng cân bằng.

### Q2. `Terminal condition` là gì? Khác gì với `truncated`?
- **`Terminal condition` (`terminated = True`):** điều kiện dừng **tự nhiên theo luật bài toán** (CartPole: vượt biên `|x| > 2.4` hoặc gậy đổ `|θ| > 12°`; MountainCar: xe chạm cờ `position ≥ 0.5`). Tại trạng thái kết thúc `TERM`, ván chấm dứt hoàn toàn nên giá trị tương lai **`V(TERM) = 0`**.
- **`truncated = True`:** ván bị **cắt ngang vì hết giới hạn thời gian** (`500` bước ở CartPole, `200` bước ở MountainCar), không phải do thất bại tự nhiên.

### Q3. 3 thuật toán DP (`VI`, `PI-iter`, `PI-spsolve`) có "learning curve" không?
- **Không có learning curve theo episode** giống Random Agent hay Q-learning/DQN, vì DP là **lập kế hoạch offline (planning)**: nó chỉ đọc bảng `(P̂, R̂)` đã thu ở Phase 2 chứ **không chơi thêm ván nào trên môi trường thật** trong lúc giải.
- Thay vào đó, DP có **đường hội tụ (Convergence Curve)** ([`convergence.png`](../experiments/phase3_dp/plots/nb_10/convergence.png)): trục ngang là **số sweep / vòng lặp**, trục dọc là **độ thay đổi lớn nhất `max|ΔV|`** (hoặc giá trị `V_mean` tăng dần qua từng vòng).

### Q4. Sau khi Phase 2 tạo ra `P̂` và `R̂`, 3 thuật toán DP ở Phase 3 chạy "sweep" như thế nào và dừng khi nào?
- **1 sweep** = 1 lượt duyệt qua toàn bộ `S` ô (`10,000` ô ở 10 bins) để cập nhật lại bảng `V[s]` một lần.
- **`Value Iteration (VI)`:** lặp 1 vòng duy nhất — mỗi sweep chọn nút có điểm kỳ vọng cao hơn cho từng ô; **dừng khi** ô thay đổi nhiều nhất `< 10⁻⁶` (`969` sweeps ở 10 bins).
- **`PI-iter`:** gồm 2 vòng lồng nhau — vòng trong chạy nhiều sweep để chấm điểm chính xác chiến lược `π` hiện tại (dừng khi `< 10⁻⁷`), vòng ngoài soi lại từng ô xem có nút nào tốt hơn không; **dừng khi `0` ô muốn đổi nút** (`8` vòng ngoài, tổng `4,676` sweeps).
- **`PI-spsolve`:** **không sweep lặp** ở bước đánh giá, mà giải thẳng hệ phương trình tuyến tính 1 phát ra ngay `V`; vòng ngoài cũng **dừng khi `0` ô đổi nút** (`8` lần giải hệ).

### Q5. MDP có phải là một thuật toán học máy không? Phase 2 thực chất đang làm gì?
- **MDP không phải thuật toán học** — nó chỉ là **cách mô hình hóa (trừu tượng hóa) bài toán** thành 5 thành phần `(S, A, P, R, γ)`.
- **Phase 2** dùng **thống kê đếm tần suất (ước lượng cực đại hợp lý — MLE)** từ `500,000` mẫu rời rạc để dựng bảng xấp xỉ `(P̂, R̂)`.
- **Phase 3** mới là bước **lập kế hoạch (Dynamic Programming)** trên mô hình `(P̂, R̂)` đó để tìm chiến lược tối ưu `π*`.

---

## Phần B — Câu hỏi phản biện giảng viên thường hỏi về kết quả Lab 1

### Q6. Tại sao `PI-spsolve` chỉ cần `8` vòng ngoài (ít hơn `VI` hơn `120×`) nhưng chạy chậm nhất (`10.1s` ở 10 bins, `120.2s` ở 14 bins) và ngốn RAM nhất (`516.5 MB`)?
- Dù ma trận `P_π` ban đầu rất thưa (chỉ có vài số khác `0` mỗi hàng), nhưng khi giải trực tiếp hệ tuyến tính `10,001` hay `38,417` ẩn trên lưới **4 chiều**, phép khử phân rã LU làm **bảng trung gian bị phình dày lên rất nhiều (hiện tượng LU fill-in)** → mỗi vòng giải hệ tốn tới `1.26s` (10 bins) và `10.9s` (14 bins), đồng thời ăn thêm **`+389 MB` RAM** native C/SuperLU (đo thực tế bằng subprocess riêng + `psutil`, vì `tracemalloc` không thấy bộ nhớ C này).

### Q7. Tại sao `PI-iter` cần tổng số sweep gấp `4.8×` `VI` (`4,676` vs `969` ở 10 bins) nhưng thời gian chạy gần bằng nhau (`1.015s` vs `0.905s`)?
- Vì **1 sweep của `PI-iter` rẻ hơn `4.3×` so với 1 sweep của `VI`** (`0.217 ms` vs `0.934 ms`):
  - Mỗi sweep của `VI` phải nhân **cả 2 ma trận `P_0` và `P_1`** rồi so sánh `max`.
  - Mỗi sweep vòng trong của `PI-iter` chỉ nhân **1 ma trận `P_π`** (nửa số phần tử khác `0`) và không cần lấy `max`.

### Q8. Tại sao tăng độ mịn từ `10` lên `14` bins lại làm điểm chơi thật không tăng mà còn giảm nhẹ (`329.2 → 325.3`)?
- Do cố định ngân sách **`500,000` mẫu** cho cả hai mức: tăng từ `10⁴ = 10,000` lên `14⁴ = 38,416` ô làm mật độ mẫu bị **pha loãng gần `4×`** (mật độ tại các ô đi qua trên game thật tụt từ **`25.6`** xuống chỉ còn **`6.2` mẫu/cặp**).
- Hậu quả: giảm được sai số gộp ô nhưng **sai số ước lượng xác suất (nhiễu) tăng mạnh** và xuất hiện **`21.98%` số ô bão hòa ảo ở `V ≈ 100`**, nên hiệu năng thật không cải thiện trong khi tốn thời gian gấp `4.7×–11.9×`.

### Q9. Tại sao ở `NB = 14` lại có tới `21.98%` (`8,444` ô) đạt giá trị trần `V ≈ 100`?
- Với `γ = 0.99` và thưởng `+1`/bước, giá trị lớn nhất có thể nếu sống mãi mãi là `1 / (1 - 0.99) = 100`.
- Ở `NB = 14`, vì mỗi cặp chỉ có trung bình `6.5` mẫu nên ở vùng an toàn giữa sân tồn tại các cụm ô tạo thành **vòng lặp kín hoàn toàn không có mẫu nào rơi vào `TERM`**. Mô hình DP nhìn bảng đó và **ảo tưởng** rằng ở trong cụm đó sẽ sống bất tử (`V = 100`), làm mất độ dốc giá trị giúp kéo xe về tâm.

### Q10. Tại sao chiến lược DP mới đạt trung bình `329.2` (`17%` chạm `500`) chứ chưa đạt `500/500`? Lỗi nằm ở đâu?
- Phân tích từng ván trên `100` ván `CartPole-v1` thật cho thấy:
  - **`0 / 100` ván bị đổ gậy** (`|θ| > 12°`) — DP giữ thăng bằng góc gậy cực tốt!
  - **`100%` các ván dừng sớm (`83/83` ở 10 bins, `82/82` ở 14 bins) đều do xe trôi dần vượt biên ngang `|x| ≥ 2.4`.**
- **Nguyên nhân:** Dữ liệu Phase 2 lấy mẫu **đồng đều khắp hộp 4D** (không tập trung vào quỹ đạo cân bằng thực tế) nên vùng trung tâm chỉ có ~`25.6` mẫu/cặp, cộng thêm mỗi ô trục `x` khá rộng (`0.48 m` ở 10 bins) làm mờ chuyển động trôi chậm của xe.

### Q11. Nếu cặp `(s, a)` chưa từng có mẫu (`n = 0`, xuất hiện `110` cặp = `0.143%` ở `NB = 14`) thì xử lý thế nào?
- Ta dùng **quy ước bảo thủ**: gán cặp chưa thăm chuyển thẳng sang `TERM` với xác suất `1.0` và thưởng `R = 0`.
- **Lý do:** (1) Ngăn DP ảo tưởng gán điểm cao cho vùng chưa có dữ liệu; (2) Đảm bảo tổng mọi hàng của ma trận `P` đều đúng bằng `1.0` để hệ tuyến tính `(I - γP_π) V = R_π` luôn có nghiệm duy nhất.

### Q12. Tại sao khi kiểm tra chéo `PI-iter` vs `PI-spsolve`, ngưỡng dừng `ε = 10⁻⁶` lại cho sai số `6.62 × 10⁻⁵ > 10⁻⁵`, buộc phải siết `ε_eval = 10⁻⁷`?
- Với hệ số chiết khấu `γ = 0.99`, sai số còn sót lại khi dừng vòng lặp có thể bị khuếch đại lên tới **`γ / (1 - γ) = 99` lần** ngưỡng dừng. Do đó dừng ở `10⁻⁶` chỉ đảm bảo sai số `< 9.9 × 10⁻⁵`; siết xuống **`10⁻⁷`** mới chắc chắn sai số `< 9.9 × 10⁻⁶ < 10⁻⁵` (thực đo đạt `6.64 × 10⁻⁶` ở 10 bins và `1.96 × 10⁻⁶` ở 14 bins).
