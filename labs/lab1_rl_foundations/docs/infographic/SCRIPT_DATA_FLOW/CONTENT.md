# Bộ Infographic Sổ Soi Biến Luồng Code (`SCRIPT_DATA_FLOW` · `CONTENT.md`)

- **Motivation/Background**: [SCRIPT_DATA_FLOW.md](../../SCRIPT_DATA_FLOW.md) theo dõi chi tiết giá trị và `shape` của từng biến qua 7 file trong `src/`. Nếu nhồi cả 6 mắt xích vào 1 ảnh sẽ quá nhiều chữ khiến AI tạo ảnh bị méo ký tự và người xem rối mắt.
- **Purpose**: Quy hoạch bộ **3 ảnh infographic 16:9 đồng bộ phong cách** (cùng tông với [DP_FLOW/mdp_dp_pipeline.png](../DP_FLOW/mdp_dp_pipeline.png)), cung cấp sẵn **3 Prompt ít chữ (không dấu tiếng Việt)** để đưa sang AI tạo ảnh khác sinh hình nét, kèm lời thuyết trình ngắn (~15 giây/ảnh).
- **Overview Pipeline**: `Ảnh 1: Discretize & Sample (4D -> 5595 -> 500K)` → `Ảnh 2: Sparse MDP & DP Solve (CSR 10,001² -> VI/PI -> π*[5595]=1)` → `Ảnh 3: O(1) Inference & Eval (obs -> 5455 -> action 1 -> 329.2)`.
- **Detailed Plan**: §1 Đề xuất số lượng ảnh & bố cục · §2 Quy ước đặt tên ảnh sau khi gen · §3 Ba Prompt chuẩn copy cho AI tạo ảnh · §4 Lời thuyết trình tiếng Việt ngắn đi kèm từng ảnh.
- **References**: [SCRIPT_DATA_FLOW.md](../../SCRIPT_DATA_FLOW.md), [DP_FLOW/CONTENT.md](../DP_FLOW/CONTENT.md), [src/README.md](../../../src/README.md), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md), [NAMING_CONVENTION.md](../../../../../agents/rules/NAMING_CONVENTION.md).
- **Created**: 2026-12-23T16:56:00+07:00
- **Last Updated**: 2026-12-23T16:56:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [1. Đề xuất số lượng ảnh & bố cục tối ưu](#1-đề-xuất-số-lượng-ảnh--bố-cục-tối-ưu)
- [2. Vị trí & tên file ảnh chuẩn sau khi gen](#2-vị-trí--tên-file-ảnh-chuẩn-sau-khi-gen)
- [3. Bộ 3 Prompt chuẩn copy cho AI tạo ảnh (16:9)](#3-bộ-3-prompt-chuẩn-copy-cho-ai-tạo-ảnh-169)
  - [Prompt 1 — `01_discretize_and_sample.png`](#prompt-1--01_discretize_and_samplepng)
  - [Prompt 2 — `02_mdp_and_dp_solve.png`](#prompt-2--02_mdp_and_dp_solvepng)
  - [Prompt 3 — `03_inference_and_eval.png`](#prompt-3--03_inference_and_evalpng)
- [4. Lời thuyết trình ngắn (~15 giây / ảnh)](#4-lời-thuyết-trình-ngắn-15-giây--ảnh)

---

## 1. Đề xuất số lượng ảnh & bố cục tối ưu

- **Số lượng tối ưu: `3` ảnh** (tỷ lệ ngang `16:9`, mỗi ảnh đúng **3 card từ trái sang phải**).
- **Lý do chọn `3` ảnh thay vì `1` hay `6`:**
  - `1` ảnh (đã có `DP_FLOW/mdp_dp_pipeline.png`): chỉ đủ tổng quan 4 bước, nhồi thêm `shape`, ô `5595`, ma trận thưa, `Q(s,a)` sẽ vỡ chữ.
  - `6` ảnh (mỗi file 1 ảnh): loãng mạch, khó chiếu gọn trong 1–2 phút.
  - **`3` ảnh × `3` khung** tách đúng 3 pha dữ liệu: **(1) Chuẩn hóa & Thu mẫu** → **(2) Xây MDP & Giải DP** → **(3) Tra bảng & Chấm điểm thật**.
- **Nguyên tắc chống lỗi chữ khi gen bằng AI:**
  - Trong ảnh **chỉ dùng nhãn ngắn tiếng Anh/ký hiệu số không dấu** (tối đa `8–10` cụm chữ ngắn/ảnh).
  - Tuyệt đối không đưa câu văn tiếng Việt, không đưa công thức dài hay đoạn code vào ảnh — toàn bộ diễn giải nằm ở §4 của file `CONTENT.md` này.
  - Cả 3 prompt khóa chung 1 **Style Lock** (flat vector trắng-xám `#F8FAFC`, card bo góc đổ bóng nhẹ, 4 màu nhấn đồng nhất: Xanh dương `#2563EB`, Vàng cam `#D97706`, Xanh ngọc `#059669`, Đỏ nhẹ `#DC2626` cho `TERM`) để ghép slide cực đồng bộ với `DP_FLOW/mdp_dp_pipeline.png`.

---

## 2. Vị trí & tên file ảnh chuẩn sau khi gen

Sau khi gen ảnh xong bằng công cụ ngoài (Nano Banana / Imagen 3 / GPT Image / Ideogram / Recraft), lưu đúng vào thư mục này (`labs/lab1_rl_foundations/docs/infographic/SCRIPT_DATA_FLOW/`) với tên `snake_case`:

| STT | Tên file lưu theo rules | Nội dung chính | Mục tương ứng trong `SCRIPT_DATA_FLOW.md` |
| :-: | :--- | :--- | :--- |
| 1 | `01_discretize_and_sample.png` | `4D obs` → `10^4 grid (5595)` → `500K Transitions` | Mục 2 (`discretizer.py`) & Mục 3a (`TransitionSampler`) |
| 2 | `02_mdp_and_dp_solve.png` | `Sparse CSR 10,001²` → `VI 969 / PI 8` → `Q & π*[5595]=1` | Mục 3b–5 (`EmpiricalModel`, `MDP`, `ValueIteration`, `PolicyIteration`) |
| 3 | `03_inference_and_eval.png` | `Real obs -> 5455` → `O(1) Lookup π*` → `329.2 vs 25.2` | Mục 1 & Mục 6 (`PolicyAgent`, `play_episodes`, `plots.py`) |

---

## 3. Bộ 3 Prompt chuẩn copy cho AI tạo ảnh (16:9)

> **Gợi ý tool gen chữ chuẩn nhất:** Ideogram 2.0/3.0, GPT Image (ChatGPT), Imagen 3 / Nano Banana, hoặc Recraft V3. Chọn tỷ lệ **16:9 (landscape)** và dán nguyên khối prompt dưới đây.

### Prompt 1 — `01_discretize_and_sample.png`

```text
Clean modern flat vector technical infographic, 16:9 widescreen, pure light slate background (#F8FAFC), 3 equal rounded white cards arranged left to right connected by bold colorful directional arrows, subtle soft shadows, crisp geometric sans-serif typography, minimal text only, high readability, matching minimalist textbook diagram style.

Card 1 (blue header "1. STATE 4D"): Minimal flat icon of a CartPole cart with upright pole on a horizontal track, below it 4 clean horizontal slider bars with tiny indicator dots representing 4 continuous inputs, clean pill badge at bottom: "4 FLOATS".

Blue arrow pointing right to Card 2.

Card 2 (amber header "2. DISCRETIZE"): Clean isometric 3D/4D grid cube diagram with one highlighted glowing amber cell in the grid, below it bold dark number "5595", clean pill badge at bottom: "10^4 + TERM".

Amber arrow pointing right to Card 3.

Card 3 (teal header "3. SAMPLE"): Clean stacked minimalist data table illustration with 5 neat color-coded column bars (blue, orange, green, blue, red dot), clean pill badge at bottom: "500K ROWS".

Strict rules: NO paragraphs, NO small unreadable labels, NO code snippets, NO watermarks, generous white space, ultra crisp edges, flat editorial UI style.
```

### Prompt 2 — `02_mdp_and_dp_solve.png`

```text
Clean modern flat vector technical infographic, 16:9 widescreen, pure light slate background (#F8FAFC), 3 equal rounded white cards arranged left to right connected by bold colorful directional arrows, subtle soft shadows, crisp geometric sans-serif typography, minimal text only, high readability, matching minimalist textbook diagram style.

Card 1 (blue header "1. SPARSE MDP"): Clean square matrix grid mostly pure white cells with only 5 small blue dots scattered on one highlighted row and 1 solid red cell at the bottom-right corner labeled "TERM", bold pill badge at bottom: "10,001 x 10,001".

Blue arrow pointing right to Card 2.

Card 2 (amber header "2. DP SOLVE"): Minimalist circular iteration loop icon around a clean downward-sloping exponential convergence curve dropping sharply to zero, bold pill badge at bottom: "VI 969 | PI 8".

Amber arrow pointing right to Card 3.

Card 3 (emerald green header "3. OPTIMAL π*"): Clean two-bar comparison chart showing a short gray bar labeled "26.0" on the left and a tall bright emerald green bar labeled "47.7" with a checkmark on the right, plus a bold right-arrow icon, clean pill badge at bottom: "π*[5595] = 1".

Strict rules: NO paragraphs, NO long formulas, NO dense text, NO watermarks, generous white space, ultra crisp vector lines, flat editorial UI style.
```

### Prompt 3 — `03_inference_and_eval.png`

```text
Clean modern flat vector technical infographic, 16:9 widescreen, pure light slate background (#F8FAFC), 3 equal rounded white cards arranged left to right connected by bold colorful directional arrows, subtle soft shadows, crisp geometric sans-serif typography, minimal text only, high readability, matching minimalist textbook diagram style.

Card 1 (blue header "1. ENCODE OBS"): Minimal flat icon of a real CartPole cart balancing an upright pole with tiny motion arrows, flowing into a clean highlighted number chip "5455", clean pill badge at bottom: "(5, 4, 5, 5)".

Blue arrow pointing right to Card 2.

Card 2 (amber header "2. O(1) LOOKUP"): Minimalist vertical lookup table icon with a magnifying arrow pointing directly at one glowing highlighted row displaying a bold right arrow icon "→ 1", clean pill badge at bottom: "TABLE π*".

Amber arrow pointing right to Card 3.

Card 3 (emerald green header "3. EVAL 100 EP"): Clean bar comparison chart with a very short slate gray bar labeled "25.2" next to a tall emerald green bar labeled "329.2" with a green checkmark above it, clean pill badge at bottom: "0 FALLS".

Strict rules: NO paragraphs, NO small unreadable text, NO clutter, NO watermarks, generous white space, ultra crisp vector style, flat editorial UI aesthetic.
```

---

## 4. Lời thuyết trình ngắn (~15 giây / ảnh)

- **Ảnh 1 (`01_discretize_and_sample.png` — Rời rạc hóa & Thu mẫu):**
  *"Mỗi trạng thái CartPole là `4` số thực liên tục. `StateDiscretizer` chia mỗi chiều thành `10` khoảng (`shape = (10,10,10,10)`) nên 1 trạng thái được nén thành đúng 1 mã ô như `5595`, cộng thêm ô `TERM = 10000`. Sau đó `TransitionSampler` sinh `500,000` bước độc lập gồm `(obs, a, r, next_obs, terminated)`."*
- **Ảnh 2 (`02_mdp_and_dp_solve.png` — Xây MDP thưa & Giải DP):**
  *"`EmpiricalModel` đếm tần suất từ 500k dòng để tạo 2 ma trận xác suất thưa `10,001 × 10,001` (mỗi hàng chỉ có vài ô khác `0`, như ô `5595` chỉ nhảy sang 5 ô kế tiếp). Đưa vào DP giải hoàn toàn offline (`969` lượt VI hoặc `8` vòng PI), ta được bảng `Q` và chọn hành động lớn hơn — ví dụ ở ô `5595`, đẩy phải `47.7` áp đảo đẩy trái `26.0` nên lưu `π*[5595] = 1`."*
- **Ảnh 3 (`03_inference_and_eval.png` — Chơi thật & Kết quả):**
  *"Khi chạy trên CartPole thật, `PolicyAgent` chỉ cần nén `obs` thành mã ô (ví dụ bước đầu ra `5455`) rồi tra bảng `π*` trong `O(1)` để bấm ngay nút `1`. Qua `100` ván, điểm trung bình vọt từ `25.2` (Random) lên `329.2` và không ván nào bị đổ gậy."*
