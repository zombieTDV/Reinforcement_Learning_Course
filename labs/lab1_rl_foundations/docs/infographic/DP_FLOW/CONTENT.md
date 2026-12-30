# Infographic Luồng Sample → MDP → DP → Inference (`CONTENT.md`)

- **Motivation/Background**: Infographic `mdp_dp_pipeline.png` chủ đích lược giản tối đa chữ để hiển thị sạch và trực quan trên slide/báo cáo. Cần một tài liệu đồng hành siêu ngắn bằng văn nói tự nhiên để người thuyết trình chỉ thẳng vào từng khối mà giải thích trôi chảy toàn bộ luồng dữ liệu Phase 2 → Phase 3.
- **Purpose**: Lưu giữ lời thuyết trình ngắn gọn (~45 giây), bảng ánh xạ `Input → Output` và 3 ý chốt vấn đáp đi kèm trực tiếp với ảnh [mdp_dp_pipeline.png](mdp_dp_pipeline.png).
- **Overview Pipeline**: `1. SAMPLE (500K)` → `2. MDP (P̂(s'|s,a), 10,001²)` → `3. DP (π*, 0.9s)` → `4. PLAY (329.2, 14.8×)`.
- **Detailed Plan**: Ảnh Infographic · §1 Lời thuyết trình ngắn (~45 giây) · §2 Bảng Input → Xử lý → Output theo 4 chặng · §3 Ba ý chốt dự phòng khi cô hỏi xoáy.
- **References**: [mdp_dp_pipeline.png](mdp_dp_pipeline.png), [FINAL_REPORT.md](../../reports/FINAL_REPORT.md), [FINAL_REPORT_SLIDE.html](../../presentation/FINAL_REPORT_SLIDE.html), [INPUT_OUTPUT.md](../../INPUT_OUTPUT.md), [01_lab1_foundations_walkthrough.ipynb](../../../notebooks/01_lab1_foundations_walkthrough.ipynb), [config_lab1_csr.yaml](../../../configs/config_lab1_csr.yaml), [model_audit.py](../../../legacy/model_audit.py), [phase3_dp_core.py](../../../legacy/phase3_dp_core.py), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-21T15:14:32+07:00
- **Last Updated**: 2026-12-21T15:22:02+07:00

`[STATUS: ACTIVE]`

---

![Infographic luồng Sample -> Model-Based MDP -> Dynamic Programming -> Play (CartPole-v1, NB = 10)](mdp_dp_pipeline.png)

## Table of Contents

- [1. Lời thuyết trình ngắn (~45 giây)](#1-lời-thuyết-trình-ngắn-45-giây)
- [2. Bảng Input → Xử lý → Output theo 4 chặng](#2-bảng-input--xử-lý--output-theo-4-chặng)
- [3. Ba ý chốt dự phòng khi cô hỏi xoáy](#3-ba-ý-chốt-dự-phòng-khi-cô-hỏi-xoáy)

---

## 1. Lời thuyết trình ngắn (~45 giây)

> **Mở đầu (chỉ cả 4 khung):**
> *"Đây là toàn bộ luồng của Lab 1 — đi từ lúc chưa biết luật chơi cho tới khi xe CartPole tự giữ được cây gậy đứng vững."*

1. **Khung 1 — `1. SAMPLE` (`500K`):**
   *"Bước 1, tụi em cho môi trường CartPole sinh **500 nghìn mẫu** — mỗi mẫu ghi lại 1 bước: xe đang ở đâu, đẩy hướng nào, và bước sau trôi sang đâu."*
2. **Khung 2 — `2. MDP` (`P(s'|s,a)` · `10,001²`):**
   *"Vì trạng thái là số thực vô hạn nên tụi em **chia mỗi chiều thành 10 ô** — gom lại thành **10,000 ô sống** cộng **1 ô thua `TERM`**. Sau đó đếm xem từ ô này bấm nút này thì hay nhảy sang ô nào rồi chia cho tổng số lần gặp, ra bản đồ xác suất **`P̂(s'|s,a)`**. Bảng này cực thưa — hầu hết bằng 0 — nên lưu rất nhẹ."*
3. **Khung 3 — `3. DP` (`π*` · `0.9s`):**
   *"Có bản đồ rồi thì đưa cho **Dynamic Programming (VI/PI)** tự tính hoàn toàn trên lý thuyết, **không cần chơi thật**. Chỉ mất chưa tới **1 giây**, thuật toán xuất ra **bảng chiến lược `π*`**: quy định sẵn đứng ở ô nào thì đẩy Trái hay Phải."*
4. **Khung 4 — `4. PLAY` (`329.2` · `14.8×`):**
   *"Tới lúc chơi thật (**Inference**), tụi em bỏ hết bảng xác suất đi, chỉ giữ đúng **bảng `π*`**. Mỗi bước xe chỉ cần đổi trạng thái hiện tại ra mã ô rồi **tra bảng** trong tích tắc để bấm nút — điểm vọt từ **22** (Random) lên **329.2**, và **0/100 ván bị đổ gậy**."*

---

## 2. Bảng Input → Xử lý → Output theo 4 chặng

*(Ví dụ mốc cân bằng tối ưu `NB = 10` bins ⇒ `10,000` ô sống `0..9999` + `1` ô thua `TERM = 10,000`)*

| Chặng | Input | Xử lý chính | Output & Nơi lưu |
| :--- | :--- | :--- | :--- |
| **1. SAMPLE** | [config_lab1_csr.yaml](../../../configs/config_lab1_csr.yaml) (`500k` mẫu, hộp `±2.4/±3/±12°/±3`, `seed=42`) | Lấy mẫu đều 4 chiều và chạy 1 bước vật lý CartPole | Bảng `500,000` dòng `(s, a, r, s', terminated)` tại `phase2_model_audit/results/cartpole_500k.npz` |
| **2. MDP** | `500,000` dòng sample + `NB = 10` bins | Đổi 4 số thực → mã ô `s_id`; đếm tần suất và chia `n_sa` | `counts_a{0,1}.npz`, `n_sa.npz` → nạp thành 2 ma trận thưa `P[0], P[1]` (`10,001×10,001`) & bảng `R` (`10,001×2`) |
| **3. DP** | `P[0], P[1]`, `R`, `γ = 0.99`, `ε = 1e-6` | Lặp phương trình Bellman (VI/PI) **offline** đến hội tụ | `phase3_dp/results/nb_10/dp_solution.npz` gồm `V*` (`10,001`), `Q*` (`10,001×2`), **`π*`** (`10,001` số `0/1`) |
| **4. PLAY** | Bộ chia ô `StateDiscretizer(10)` + **bảng `π*`** | Nhận `obs` thật → `clip` → `s_id` → tra `action = π*[s_id]` | Điểm trung bình **`329.2 ± 114.1`** (`100` ván, `0/100` đổ gậy — gấp `14.8×` Random) |

---

## 3. Ba ý chốt dự phòng khi cô hỏi xoáy

- **Vì sao dùng ma trận thưa (CSR) cho `P̂`?** Bảng `10,001 × 10,001` có hơn 100 triệu ô, nhưng mỗi hàng chỉ nhảy tới vài ô kế cận (99.9%+ là số `0`), nên lưu thưa giúp gọn vài MB thay vì nổ RAM.
- **Ô đỏ `TERM` & ô trống xử lý thế nào?** Ô `TERM` tự lặp vào chính nó với xác suất `1.0` và `R = 0` để khóa ván đã thua; ô nào chưa có mẫu (`n_sa = 0`) cũng bị nối bảo thủ về `TERM` để tránh chia cho `0`.
- **Lúc chơi thật có học thêm không?** **Không** — Inference của DP dạng bảng thuần túy là **tra từ điển `O(1)`**: đổi 4 số thực thành mã ô `s_id` rồi đọc thẳng nút bấm `π*[s_id]`.
