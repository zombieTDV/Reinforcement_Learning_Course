# Infographic Bảng 500K Samples (`RAW → DISCRETE`) (`CONTENT.md`)

- **Motivation/Background**: Trực quan hóa hình thù thật của tập `500,000` mẫu chuyển trạng thái ngay trước và sau khi rời rạc hóa (`encode`), giải thích rõ vì sao cờ `done = True` được gộp thẳng vào cột `s'` bằng mã `10000 (TERM)`.
- **Purpose**: Lưu giữ ảnh [img.png](img.png) cùng lời thuyết trình ngắn (~15 giây) và bảng đối chiếu cấu trúc 11 cột thô → 4 cột rời rạc.
- **Overview Pipeline**: `1. RAW SAMPLES · 500K (500,000 × 11)` → `encode (10 bins)` → `2. DISCRETE · (s, a, r, s') (500,000 × 4, done=True → 10000 · TERM)`.
- **Detailed Plan**: Ảnh Infographic · §1 Lời thuyết trình ngắn (~15 giây) · §2 So sánh bảng thô vs bảng rời rạc.
- **References**: [img.png](img.png), [FINAL_REPORT_SLIDE.html](../../presentation/FINAL_REPORT_SLIDE.html), [SCRIPT_DATA_FLOW.md](../../SCRIPT_DATA_FLOW.md), [empirical_model.py](../../../src/empirical_model.py), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-27T22:39:00+07:00
- **Last Updated**: 2026-12-27T22:39:00+07:00

`[STATUS: ACTIVE]`

---

![Infographic bảng 500K Samples: 500,000 x 11 liên tục -> encode (10 bins) -> 500,000 x 4 rời rạc (s, a, r, s') với done = True -> 10000 TERM](img.png)

## 1. Lời thuyết trình ngắn (~15 giây)

> *"Tập dữ liệu thu mẫu gồm **`500,000` hàng** (từ `0` đến `499,999`). Lúc mới thu từ CartPole, mỗi hàng có **5 trường (`11` cột phẳng)**: `obs (4 số)`, `a`, `r`, `next_obs (4 số)` và cờ `done`. Sau khi qua `encode (10 bins)`, bảng nén gọn còn đúng **4 cột rời rạc `(s, a, r, s')`** — mọi dòng có `done = True` được gộp thẳng vào cột `s'` bằng mã ô đỏ **`10000 (TERM)`**, sẵn sàng để đếm ra ma trận MDP."*

## 2. So sánh nhanh hai bảng

| Giai đoạn | Shape | Các cột | Xử lý trạng thái thua |
| :--- | :---: | :--- | :--- |
| **1. Raw Samples (`TransitionSampler`)** | `500,000 × 11` | `obs (4)`, `a`, `r`, `next_obs (4)`, `done` | Lưu riêng ở cột boolean `done` (`7.72% True`) |
| **2. Discrete Table (`EmpiricalModel.fit`)** | `500,000 × 4` | `s`, `a`, `r`, `s'` | Gộp `done = True` thành `s' = 10000 (TERM)` |
