# Dàn Ý Thuyết Trình 14 Slide — Lab 1 (`SLIDE_CONTENT.md`)

- **Motivation/Background**: [FINAL_REPORT_SLIDE.html](FINAL_REPORT_SLIDE.html) chứa nhiều bảng số liệu, công thức và biểu đồ chi tiết; cần một bản ghi chú cực gọn để người trình bày liếc nhanh từng slide mà không bị rối chữ.
- **Purpose**: Cung cấp dàn ý thuyết trình siêu ngắn gọn cho đủ `14` slide (`#s1` → `#s14`), mỗi ý phân tích tối đa `1` dòng, khớp 100% số liệu thực nghiệm Lab 1 (`seed = 42`).
- **Overview Pipeline**: `Slide 1` (Tổng quan) → `Slide 2–4` (Phase 1: Env, HUD & Random) → `Slide 5–9` (Phase 2: Bins, 500K Samples & MDP CSR) → `Slide 10–13` (Phase 3: VI/PI, 3 bảng đầu ra & Eval thật) → `Slide 14` (Bản chất DP).
- **Detailed Plan**: 14 mục tương ứng trực tiếp 1–1 với 14 slide trong [FINAL_REPORT_SLIDE.html](FINAL_REPORT_SLIDE.html).
- **References**: [FINAL_REPORT_SLIDE.html](FINAL_REPORT_SLIDE.html), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [REQUIREMENT.md](../REQUIREMENT.md), [SCRIPT_DATA_FLOW.md](../SCRIPT_DATA_FLOW.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-29T17:00:29+07:00
- **Last Updated**: 2026-12-29T17:00:29+07:00

`[STATUS: ACTIVE]`

---

> **Nhịp trình bày gợi ý:** `14` slide · ~6–8 phút (`20–35s`/slide) · Chuyển slide bằng `←/→` hoặc nút `G1/G2` (`Gán phím`).

## Slide 1 — Tổng quan · KPI · Mục tiêu & Thư viện (`#s1`)

- **Chốt ngay kết quả (4 KPI):** Từ Random chỉ `22.3` điểm → xây MDP `10 bins` phủ `100%` (`500k` mẫu) → giải VI chỉ `0.905s` → đạt **`329.2`** điểm (**gấp `14.8×`**, `0/100` ván đổ gậy).
- **Mục tiêu Lab 1:** Nắm vòng lặp Agent–Env trên Gymnasium, đo mốc Random, mô hình hóa MDP rời rạc và giải bằng Dynamic Programming.
- **Môi trường cài đặt:** Python `3.13.14`, `gymnasium 1.4.0`, `numpy`, `scipy` (ma trận thưa CSR), `matplotlib`, `psutil`, `pygame`.

---

## Slide 2 — 2a. Môi trường CartPole-v1 & MountainCar-v0 · Code Gym (`#s2`)

- **CartPole-v1:** State liên tục `4` số (`x, v, θ, ω`), action rời rạc `2` nút (trái/phải), thưởng `+1`/bước, tối đa `500` bước.
- **MountainCar-v0:** State liên tục `2` số (`x, v`), action rời rạc `3` nút (trái/trôi/phải), phạt `-1`/bước, tối đa `200` bước.
- **Luồng code chuẩn Gymnasium:** `make` → `reset` → lặp `step(action)` trả cố định `5` giá trị `(obs, r, terminated, truncated, info)` → dừng khi 1 trong 2 cờ `True` → `close`.

---

## Slide 3 — 2b. Demo HUD, 5 Video minh họa & 5 Câu hỏi Mục 2 (`#s3`)

- **HUD & Video:** Minh họa trực quan 4 thông số state và khác biệt giữa `terminated` (thua/đạt đích thật) với `truncated` (hết giờ `500`/`200` bước). *(Mở nhanh 1–2 video nếu cần.)*
- **Điểm chốt 5 câu hỏi:** State cả 2 bài đều **liên tục** (vô hạn trạng thái), còn Action đều **rời rạc** (`2` và `3` lựa chọn).
- **Thiết kế reward:** CartPole cộng `+1` để khuyến khích giữ lâu; MountainCar trừ `-1` để ép xe chạm cờ `≥ 0.5` càng sớm càng tốt.

---

## Slide 4 — 3. Random Agent & Quy trình RL (`200` ván, `seed = 42`) (`#s4`)

- **Random Agent là gì:** Bấm nút ngẫu nhiên đều, bỏ qua hoàn toàn state và reward, không hề học.
- **Kết quả:** CartPole đạt `23.76 ± 14.05` (10k ván: `22.26`), MountainCar dính chặt `-200.00` — cả 2 đều **`0%` hoàn thành**.
- **Nhìn 2 biểu đồ:** Nửa sau không tăng so với nửa đầu (`25.22 → 22.31`), chỉ dao động quanh mức ăn may → **bắt buộc phải có policy học được**.

---

## Slide 5 — 4. Tổng quan MDP & Infographic Luồng Dynamic Programming (`#s5`)

- **Định vị bài toán:** Single-Agent RL · **Model-Based Planning** · **Tabular DP (VI / PI)** · Episodic, hành động rời rạc.
- **Đọc nhanh 4 chặng trên ảnh:** Thu `500K` mẫu đều → dựng MDP thưa `10,001²` (CSR) → giải DP offline (`0.9s`) ra bảng `π*` → tra `O(1)` chơi thật đạt `329.2` điểm.

---

## Slide 6 — 4.1. Rời rạc hóa trạng thái — Bins (`#s6`)

- **Cách làm:** Cắt khung 4 chiều `[±2.4, ±3, ±12°, ±3]` thành `NB` ngăn đều → nén 4 chỉ số ngăn thành 1 mã ô `0 .. NB^4 - 1`, cộng thêm 1 ô thua **`TERM`**.
- **Tăng số bins:** Mỗi ô mịn hơn nhưng số trạng thái phình theo **lũy thừa bậc 4** (`4 bins: 256` → `10 bins: 10,000` → `18 bins: 104,976` ô).
- **Trade-off:** Bins ít thì thô (mất chi tiết); bins nhiều thì bùng nổ RAM, thời gian và đòi hỏi gấp nhiều lần dữ liệu mẫu.

---

## Slide 7 — 4.2a. Thu thập Samples — Cấu hình (`500,000` bước, `seed = 42`) (`#s7`)

- **Cấu hình thu mẫu:** Bốc **ngẫu nhiên đều** `500,000` bước độc lập trên cả 4 chiều (`seed = 42`), kiểm thử song song 6 mức lưới (`4..18` bins) và 5 mốc mẫu (`10k..500k`).
- **Đọc infographic bảng dữ liệu:** Lúc mới thu có **5 trường (`11` cột phẳng)** `(obs 4D, a, r, next_obs 4D, done)`.
- **Sau khi `encode (10 bins)`:** Nén gọn còn **4 cột rời rạc `(s, a, r, s')`** — mọi dòng `done = True` (`7.72%`) được gộp thẳng vào cột `s'` bằng mã đỏ **`10000 · TERM`**.

---

## Slide 8 — 4.2b. Kết quả kiểm định Samples trên 6 mức NB & Q1 / Q2 (`#s8`)

- **Q1 (Cần bao nhiêu mẫu):** Cần trung bình `≥ 5` mẫu/cặp để phủ `~99.3%` và `≥ 25` mẫu/cặp để phủ kín `100%` — với `500k` mẫu chỉ tới **`10 bins`** đạt an toàn (`min = 9` mẫu/cặp).
- **Q2 (Độ chính xác mô hình):** `R̂` đúng `100%`, còn `P̂` tiến sát game thật (`22.3`) nhất ở `14 bins` (`19.1`), rồi **sụp mạnh ở `18 bins`** (`9.0` điểm).
- **Giải thích `unseen_stop = 81.8%` (18 bins):** Tính trên **cả ván** (đi nhiều bước dồn xác suất đụng ô trống, không phải `1 - Coverage` của 1 bước) → bác bỏ `18 bins` ở `500k` mẫu.

---

## Slide 9 — 4.3. Mô hình hóa & Cấu trúc Mô hình MDP (`P` 3D · `R` 2D · `CSR`) (`#s9`)

- **Đọc infographic 3 khối (`10 bins`):** `P(s'|s,a)` là khối **3D `|A| × 10,001²`** (mỗi action 1 lát vuông), `R(s,a)` là bảng **2D `10,001 × |A|`** (`+1`, riêng `TERM = 0`).
- **Lợi ích nén thưa CSR:** Vì **`99.93%`** ô trong `P` bằng `0`, lưu CSR giảm RAM từ **`~800 MB` xuống `< 1 MB`** và nhân Bellman `P @ V` cực nhanh.
- **Trả lời 2 câu Q&A:** CartPole gốc liên tục (vô hạn state) và không cho sẵn `P(s'|s,a)` nên bắt buộc phải rời rạc hóa + ước lượng thành MDP trước khi chạy DP.

---

## Slide 10 — 4.4a. Dynamic Programming — Thuật toán VI / PI & Bảng so sánh (`#s10`)

- **Công thức chung:** Cả VI và PI đều tính `Q(s, a) = R̂ + γ Σ P̂·V` và chọn hành động bằng `argmax_a Q(s, a)`.
- **Khác biệt cốt lõi:** VI lặp cập nhật thẳng `V = max Q` tới khi `max|ΔV| < 1e-6`; PI xoay vòng `Evaluation` (tính `V^π` bằng lặp hoặc giải hệ `spsolve`) + `Improvement` tới khi `π` không đổi.
- **Độ tin cậy & kết quả bảng (`10` & `14` bins):** Cả 3 cách giải khớp policy `100%` (10 bins); **VI nhanh và nhẹ nhất (`0.905s`, `126.1 MB`)**, còn `PI-spsolve` nặng nhất (`120.2s`, `516.5 MB` ở 14 bins).

---

## Slide 11 — 4.4b. Dynamic Programming — 3 Bảng Đầu Ra (`V* → Q* → π*`) (`#s11`)

- **Đọc dây chuyền tại ô `5595`:** Bảng 1D `V*[5595] = 47.68` → lắp `R + γP·V` ra bảng 2D `Q*[5595] = [26.03, 47.68]` → lấy `argmax` ra bảng 1D **`π*[5595] = 1` (đẩy phải)**.
- **Khác biệt VI vs PI trên 3 bảng:** VI chốt `V*` xong mới rút `Q* → π*` 1 lần cuối; PI đi qua dây chuyền `V → Q → π` ở mỗi vòng ngoài.
- **Khi chơi thật (Inference):** Bỏ toàn bộ `P, R, V*, Q*` — chỉ giữ duy nhất mảng 1D **`π*`** (`10,001` số `0/1`) để tra bảng **`O(1)`**.

---

## Slide 12 — 4.4c. Dynamic Programming — Biểu đồ Hội tụ & Tài nguyên (`#s12`)

- **Q1 (Hội tụ nhanh hơn):** Tính theo số vòng ngoài thì **PI ít hơn hẳn** (`8` vs `969` vòng); tính theo thời gian chạy thật thì **VI nhanh nhất** (`0.905s` / `4.24s`), sát sau là `PI-iter` (`1.015s` / `6.31s`).
- **Q2 (Tốn tài nguyên hơn):** **`PI-spsolve`** tốn nhất vì khử LU trên lưới 4D gây phình đầy (*fill-in*), làm RAM nhảy vọt `+389 MB` và mất `10.9s`/vòng ở `14 bins`.

---

## Slide 13 — 4.4d. Đánh giá Policy DP vs Random Agent (`100` ván thật) (`#s13`)

- **Cách đánh giá đúng cho DP:** DP giải offline nên không có reward learning curve — ta cố định `π*` rồi chấm phân phối **`100` ván CartPole thật** + soi heatmap.
- **3 tiêu chí vượt trội:** Điểm TB **`329.2 ± 114.1`** (**gấp `14.8×`** Random `22.3`, ván tệ nhất `157` vẫn thắng ván tốt nhất Random `113`), hội tụ `0.905s`, **`0/100` ván đổ gậy** (`17%` chạm `500/500`).
- **Insight từ Heatmap & 3 Video Demo:** DP học tốt việc giữ gậy (nghiêng bên nào đẩy bên đó), ván dừng sớm chỉ do xe trôi chạm biên `±2.4`; mở [win_at_500step.mp4](../../experiments/phase3_dp/media/win_at_500step.mp4) hoặc [over_500step_no_truncate.mp4](../../experiments/phase3_dp/media/over_500step_no_truncate.mp4) (`2,061` bước không đổ gậy).

---

## Slide 14 — 5. Phân tích bản chất thuật toán (5 câu trọng tâm) (`#s14`)

- **Câu 1 (Cần model không?):** **Bắt buộc có** `(P, R)` — DP chỉ lập kế hoạch offline trên bảng mô hình chứ không chơi thử trong lúc giải.
- **Câu 2 (Vì sao ước lượng `P` trước?):** Môi trường thật là hộp đen vật lý không cho sẵn xác suất chuyển; ước lượng thiếu mẫu sẽ làm DP "ảo tưởng" và lệch policy.
- **Câu 3 (`100,000` state — `18 bins` còn khả thi không?):** Không khả thi thực tế với `500k` mẫu — vừa nặng giải hệ, vừa thiếu dữ liệu nghiêm trọng (`81.8%` gãy ô trống, cần `~5.25` triệu mẫu).
- **Câu 4 (Vì sao khó áp cho state liên tục?):** Dính "lời nguyền số chiều" (`|S| = NB^d`) — chia thô thì sai số cao, chia mịn thì nổ bảng và cạn mẫu.
- **Câu 5 (Ưu & Nhược lớn nhất của Model-Based DP):** **Ưu:** có model tốt là tìm `π*` cực nhanh (`0.9s`), ổn định; **Nhược:** phụ thuộc hoàn toàn vào độ chuẩn của model và bế tắc khi không gian trạng thái lớn/liên tục.
