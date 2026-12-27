# Infographic 3 Bảng Đầu Ra của Dynamic Programming (`V* → Q* → π*`) (`CONTENT.md`)

- **Motivation/Background**: Khi học Dynamic Programming, người mới dễ nhầm vai trò giữa 3 bảng `V*`, `Q*`, `π*` và không rõ bảng nào được mang đi chạy inference trên môi trường thật.
- **Purpose**: Cung cấp ảnh trực quan [img.png](img.png) theo dõi xuyên suốt 1 trạng thái cụ thể (`s = 5595`, `NB = 10`) đi qua dây chuyền `V* (1D)` → `R + γP·V` → `Q* (2D)` → `argmax` → `π* (1D)` (`O(1) PLAY`), kèm lời thuyết trình ngắn (~15 giây).
- **Overview Pipeline**: `1. V* · 1D (10,001,)` → `R + γP·V` → `2. Q* · 2D (10,001, |A|)` → `argmax` → `3. π* · 1D (10,001, · O(1) PLAY)`.
- **Detailed Plan**: Ảnh Infographic · §1 Lời thuyết trình ngắn (~15 giây) · §2 Tóm tắt 3 bảng đầu ra tại ô `5595` · §3 Điểm khác giữa VI và PI.
- **References**: [img.png](img.png), [FINAL_REPORT.md](../../FINAL_REPORT.md), [FINAL_REPORT.html](../../FINAL_REPORT.html), [FINAL_REPORT_SLIDE.html](../../FINAL_REPORT_SLIDE.html), [SCRIPT_DATA_FLOW.md](../../SCRIPT_DATA_FLOW.md), [dynamic_programming.py](../../../src/dynamic_programming.py), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-27T22:25:00+07:00
- **Last Updated**: 2026-12-27T22:25:00+07:00

`[STATUS: ACTIVE]`

---

![Infographic 3 bảng đầu ra của Dynamic Programming (NB = 10): V* (1D) -> Q* (2D) -> π* (1D) tại ô 5595](img.png)

## Table of Contents

- [1. Lời thuyết trình ngắn (~15 giây)](#1-lời-thuyết-trình-ngắn-15-giây)
- [2. Tóm tắt 3 bảng đầu ra (`NB = 10`, ô ví dụ `5595`)](#2-tóm-tắt-3-bảng-đầu-ra-nb--10-ô-ví-dụ-5595)
- [3. Phân biệt nhanh VI vs PI trên 3 bảng này](#3-phân-biệt-nhanh-vi-vs-pi-trên-3-bảng-này)

---

## 1. Lời thuyết trình ngắn (~15 giây)

> *"Đầu ra của Dynamic Programming gồm đúng **3 bảng** theo dây chuyền: đầu tiên là bảng 1D **`V*`** chấm điểm từng trạng thái (như ô `5595` đạt `47.68`, ô `TERM` khóa `0.00`); lắp `V*` vào `R + γP·V` ra bảng 2D **`Q*`** chấm riêng từng hành động (`26.03` cho trái vs `47.68` cho phải); cuối cùng lấy **`argmax`** trên từng hàng để rút ra bảng 1D **`π*`** (`π*[5595] = 1`). Khi chơi thật (**Inference**), ta bỏ luôn `V*` và `Q*`, chỉ giữ duy nhất bảng **`π*`** để tra `O(1)`."*

---

## 2. Tóm tắt 3 bảng đầu ra (`NB = 10`, ô ví dụ `5595`)

| Thứ tự | Bảng | Shape (`|S| = 10,001`) | Giá trị tại ô `5595` | Mang đi chơi thật? |
| :-: | :---: | :---: | :--- | :---: |
| **1** | **`V*`** | `(10,001,)` (1D) | `47.68` *(TERM = `0.00`)* | Không *(chỉ để vẽ heatmap / HUD)* |
| **2** | **`Q*`** | `(10,001, |A|)` (2D) | `[26.03, 47.68]` *(TERM = `[0, 0]`)* | Không *(chỉ dùng để lấy `argmax`)* |
| **3** | **`π*`** | `(10,001,)` (1D) | **`1` (đẩy phải)** | **Có — tra bảng `O(1)`** |

---

## 3. Phân biệt nhanh VI vs PI trên 3 bảng này

- **Value Iteration (VI):** Lặp cập nhật **`V`** cho tới khi hội tụ (`max|ΔV| < 1e-6`), rồi mới chạy 1 lần `V* → Q* → argmax → π*`.
- **Policy Iteration (PI):** Xoay vòng `π → tính V (Evaluation) → tính Q → argmax ra π mới (Improvement)` cho tới khi `π` không đổi nữa.
