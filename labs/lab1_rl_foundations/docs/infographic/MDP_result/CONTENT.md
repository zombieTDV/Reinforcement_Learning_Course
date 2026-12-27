![img_1.png](img_1.png)# Infographic Cấu trúc Mô hình MDP (`P` 3D · `R` 2D · `CSR`) (`CONTENT.md`)

- **Motivation/Background**: Khi xây xong mô hình MDP từ `500,000` mẫu (`NB = 10` → `10,001` trạng thái), người đọc rất dễ nhầm giữa số trạng thái (`10,000`) với kích thước bảng xác suất chuyển (`10,001²`) và chưa hình dung rõ vì sao lưu dạng thưa **CSR** tiết kiệm hàng trăm MB RAM.
- **Purpose**: Cung cấp ảnh trực quan [img.png](img.png) minh họa hình thù khối 3D `P(s'|s,a)`, bảng 2D `R(s,a)` và bộ nhớ nén **CSR**, kèm lời thuyết trình ngắn (~15 giây) và bảng shape chuẩn.
- **Overview Pipeline**: `P(s'|s,a) · 3D (|A| × 10,001²)` + `R(s,a) · 2D (10,001 × |A|)` → `MEMORY (CSR: 99.93% ZERO · < 1 MB vs 800 MB)`.
- **Detailed Plan**: Ảnh Infographic · §1 Lời thuyết trình ngắn (~15 giây) · §2 Bảng kích thước theo số hành động `|A|` · §3 Giải thích nhanh về CSR.
- **References**: [img.png](img.png), [FINAL_REPORT.md](../../FINAL_REPORT.md), [FINAL_REPORT.html](../../FINAL_REPORT.html), [FINAL_REPORT_SLIDE.html](../../FINAL_REPORT_SLIDE.html), [SCRIPT_DATA_FLOW.md](../../SCRIPT_DATA_FLOW.md), [mdp.py](../../../src/mdp.py), [empirical_model.py](../../../src/empirical_model.py), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-27T22:18:00+07:00
- **Last Updated**: 2026-12-27T22:18:00+07:00

`[STATUS: ACTIVE]`

---

![Infographic cấu trúc mô hình MDP (NB = 10): khối 3D P(s'|s,a) |A| x 10,001², bảng 2D R(s,a) 10,001 x |A|, và nén thưa CSR < 1 MB](img.png)

## Table of Contents

- [1. Lời thuyết trình ngắn (~15 giây)](#1-lời-thuyết-trình-ngắn-15-giây)
- [2. Bảng kích thước các thành phần MDP (`NB = 10`, `|S| = 10,001`)](#2-bảng-kích-thước-các-thành-phần-mdp-nb--10-s--10001)
- [3. Hai ý chốt khi cô hỏi về `10,001²` và `CSR`](#3-hai-ý-chốt-khi-cô-hỏi-về-10001²-và-csr)

---

## 1. Lời thuyết trình ngắn (~15 giây)

> *"Sau khi đếm từ `500,000` mẫu, mô hình MDP của CartPole (`10 bins`) gồm đúng 2 bảng: **`P(s'|s,a)` là khối 3D gồm `|A|` lát hình vuông `10,001 × 10,001`** (mỗi hành động 1 lát, hàng là trạng thái hiện tại `s`, cột là trạng thái kế tiếp `s'`, góc đỏ là ô thua `TERM`) và **`R(s,a)` là bảng 2D `10,001 × |A|`** (nhận `+1.0`, riêng hàng `TERM` là `0.0`). Vì **`99.93%`** ô trong `P` bằng `0` (mỗi hàng chỉ nhảy sang 5–7 ô lân cận), lưu nén theo hàng **CSR** giảm RAM từ **`~800 MB`** xuống **dưới `1 MB`** và nhân ma trận Bellman cực nhanh."*

---

## 2. Bảng kích thước các thành phần MDP (`NB = 10`, `|S| = 10,001`)

| Thành phần | Hình thù | Kích thước tổng quát | CartPole (`|A| = 2`) | Tổng quát (`|A| = 4`) | Truy cập trong code |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`P(s' \| s, a)`** | Khối **3D** | `|A| × |S|²` | `2 × 10,001²` *(nnz `~67k`/lát)* | `4 × 10,001²` | `P[a][s, s']` |
| **`R(s, a)`** | Bảng **2D** | `|S| × |A|` | `10,001 × 2` *(`~160 KB`)* | `10,001 × 4` | `R[s, a]` |
| **`V(s)`, `π*(s)`** | Vector **1D** | `|S|` | `10,001` | `10,001` | `V[s]`, `pi[s]` |

---

## 3. Hai ý chốt khi cô hỏi về `10,001²` và `CSR`

- **Tại sao là `10,001²` chứ không phải `10,001`?** Vì ma trận chuyển $P$ cần ghép mọi cặp `(ô hiện tại s, ô kế tiếp s')` — tức `10,001` hàng × `10,001` cột = diện tích hình vuông `10,001²` cho **mỗi** hành động $a$ (xếp chồng thành khối 3D `|A| × 10,001²`).
- **CSR (Compressed Sparse Row) là gì?** Lưu nén ma trận thưa **theo hàng**, vứt hết `99.93%` số `0` đi và chỉ giữ 3 mảng nhỏ (`data`, `indices`, `indptr`). Vừa giảm RAM ~800× (`800 MB → < 1 MB`), vừa tăng tốc phép nhân `P_a @ V` trong phương trình Bellman.
