# Master Prompt Video Minh Họa Quy Trình Lab 1 (`VIDEO_MASTER_PROMPT.md`)

- **Motivation/Background**: Cần một video mở đầu ngắn (~50 giây) trình chiếu mạch giải quyết bài toán Lab 1 (`CartPole-v1 → Discretize → 500K Samples → Sparse MDP CSR → Offline DP → O(1) Real Play`) bằng ngôn ngữ hình ảnh tối giản thay vì chỉ đọc slide chữ.
- **Purpose**: Lưu giữ bộ 1 Master Prompt duy nhất (`16:9`, 6 nhịp nối mượt quanh nhân vật neo CartPole / ô `5595`) sẵn sàng dán vào các công cụ AI tạo video (Sora 2, Veo 3, Kling, Runway) kèm lời đọc Voice-Over tiếng Việt khớp từng mốc giây.
- **Overview Pipeline**: `Beat 1: Random Chaos (22 steps)` → `Beat 2: Discretize (5595 + TERM)` → `Beat 3: Uniform Sampling (500K)` → `Beat 4: Sparse MDP (CSR)` → `Beat 5: Offline DP (26.0 vs 47.7 → π*)` → `Beat 6: O(1) Real Play (329 → 500, 14.8×, 0 FALLS)`.
- **Detailed Plan**: §1 Thông số đạo diễn · §2 Bản tối ưu cho **Omni 1.2 Flash (`15s` + `Extend 10s` = `25s` liền mạch)** · §3 Master Prompt đầy đủ (`50s`) · §4 Kịch bản Voice-Over tiếng Việt.
- **References**: [FINAL_REPORT_SLIDE.html](FINAL_REPORT_SLIDE.html), [SLIDE_CONTENT.md](SLIDE_CONTENT.md), [FINAL_REPORT.md](../reports/FINAL_REPORT.md), [SCRIPT_DATA_FLOW.md](../SCRIPT_DATA_FLOW.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md).
- **Created**: 2026-12-29T17:11:30+07:00
- **Last Updated**: 2026-12-29T17:14:22+07:00

`[STATUS: ACTIVE]`

---

## 1. Thông số đạo diễn

- **Thời lượng & Tỷ lệ:** `50 giây` · `16:9` widescreen · `24 fps` · `6` nhịp liên tiếp bằng match-cut.
- **Nhân vật neo xuyên suốt:** Xe **CartPole** ở khoảnh khắc gậy nghiêng mạnh sang phải (`+11°`) → mã hóa thành ô **`5595`** → tra `π*[5595] = RIGHT` để tự cứu gậy chạm mốc `500`.
- **Phong cách:** Swiss Editorial 2.5D Motion Graphics nền sáng `#F8FAFC` (đồng bộ bảng màu 4 điểm nhấn với toàn bộ infographic và slide Lab 1).
- **Công cụ khuyến nghị:** Sora 2, Google Veo 3 (Flow/Storyboard), Kling Multi-Shot, hoặc Runway Gen-4.

---

## 2. Bản chạy ngay trên Omni 1.2 Flash (`15s` + `Extend 10s` = `25s` liền mạch)

> **Lưu ý giới hạn kỹ thuật của Omni 1.2 Flash:** Lượt tạo đầu tối đa **`15s`**, mỗi lượt **Extend** nối tiếp tối đa **`10s`** (tổng liền mạch tối đa `30s`). Chọn tỷ lệ **`16:9`**, độ phân giải `1080p` (hoặc `720p` nếu muốn gen nhanh), đính kèm ảnh tham chiếu `SAMPLE_OUTPUT/img.png` + `MDP_result/img.png` + `DP_OUTPUT/img.png` để khóa bảng màu & chống vỡ chữ.

### Lượt 1 — Tạo clip mở đầu (`Duration: 15s`)

```text
15-second, 16:9 widescreen, 24fps minimalist 2.5D flat-editorial motion graphics explainer on a bright light-slate canvas (#F8FAFC), crisp matte white cards, Apple Keynote and 3Blue1Brown visual polish, strictly locked 4-color palette: Cobalt Blue (#2563EB), Warm Amber (#D97706), Emerald Green (#059669), Soft Red (#DC2626). Seamless continuous camera morphs, ultra-minimal ASCII/number labels only, subtle clean UI clicks and calm electronic pulse.

[00:00 - 00:05] RANDOM CHAOS: Centered minimalist CartPole cart on a horizontal track twitches erratically left and right; the pole falls fast past a red boundary line. Muted counter stops at "22" with a brief soft red flash. Freeze-frame as the pole tilts right (+11°), revealing 4 jittering continuous sliders underneath.

[00:05 - 00:10] DISCRETIZE TO CELL 5595: Seamless zoom-out morph—the 4 continuous sliders snap crisply into 10 amber notches each and fold into a clean isometric white grid cube (10,000 cells) with one solid red corner block labeled "TERM". The tilting-right cart beams into one glowing cobalt cell labeled "5595".

[00:10 - 00:15] 500K SAMPLES & SPARSE MDP: Luminous blue and amber particles cascade across the cube into a clean 4-column discrete table "(s, a, r, s')" flashing red "TERM" on falls ("500K SAMPLES"), then fold smoothly into two floating translucent square probability matrices stacked in 3D—99.93% empty white space, with row "5595" lighting up 5 crisp blue dots plus the red "TERM" corner ("SPARSE MDP · CSR"). Hold cleanly on the glowing sparse MDP cube for seamless continuation.

Strict rules: No paragraphs, no Vietnamese text, no dark backgrounds, no watermarks, ultra-crisp flat editorial vector graphics.
```

### Lượt 2 — Extend nối tiếp từ cuối Lượt 1 (`Duration: +10s` → Tổng `25s` liền mạch)

```text
Seamless 10-second continuation from the floating sparse MDP matrices on the same bright #F8FAFC flat-editorial canvas, identical 4-color palette (Cobalt #2563EB, Amber #D97706, Emerald #059669, Red #DC2626), smooth continuous camera motion and clean UI sound design.

[00:00 - 00:05] OFFLINE DYNAMIC PROGRAMMING: A serene wave of amber-to-emerald light ripples across the grid cube as values converge smoothly. Zoom directly into glowing cell "5595": two clean vertical bars rise side-by-side—a short muted gray bar on the left labeled "26.0" and a tall vibrant emerald bar on the right labeled "47.7" with a crisp checkmark. The left bar fades; the emerald bar snaps into one clean bold right-arrow tile: "π*[5595] →".

[00:05 - 00:10] O(1) REAL PLAY PAYOFF: Seamless match-cut back to the real CartPole tilting right (+11°). A tiny emerald chip flashes "5595 →" above the cart; the cart glides swiftly right, catches the pole upright, and balances with calm effortless grace as a crisp tabular counter climbs swiftly past "329" to emerald "500". Settle on a clean minimalist white-space end frame: balanced CartPole centered above two bold stats—"14.8× RANDOM" and "0 FALLS".

Strict rules: No paragraphs, no Vietnamese text, no dark backgrounds, no watermarks, ultra-crisp flat editorial vector graphics.
```

---

## 3. Master Prompt đầy đủ (`50s` — cho Sora 2 / Multi-Shot Storyboard)

```text
STYLE & CINEMATOGRAPHY:
A 50-second, 16:9 widescreen, 24fps minimalist 2.5D flat-editorial motion graphics explainer film in the visual craft of Apple Keynote and 3Blue1Brown on a bright modern studio canvas (#F8FAFC background, crisp matte white surfaces, soft diffused lighting, subtle architectural shadows). Strictly locked 4-color semantic palette: Cobalt Blue (#2563EB) for states/data, Warm Amber (#D97706) for computation/discretization, Emerald Green (#059669) for optimal decisions/success, Soft Red (#DC2626) for failure/TERM. Seamless continuous camera morph transitions between scenes—no jarring hard cuts. Ultra-minimal clean geometric sans-serif typography, ASCII/numbers only, zero paragraphs, zero clutter. Crisp subtle UI foley sound design (gentle clicks, soft whooshes, warm harmonic chime on success) over a calm, understated minimalist electronic pulse.

RUNNING HERO ANCHOR:
One clean geometric CartPole cart on a horizontal track balancing a slender upright pole, tracked continuously across one iconic crisis moment—the pole tilting right (+11 degrees)—which maps to one glowing cell labeled "5595".

[00:00 - 00:08] BEAT 1 — RANDOM CHAOS (THE PROBLEM):
Centered wide shot on the bright canvas. The minimalist CartPole cart twitches erratically left and right with chaotic flickering gray arrows. The pole tips past the red boundary line and collapses fast. A clean muted counter stops at "22" with a brief soft red flash. Freeze-frame right as the pole tilts right (+11°): 4 sleek continuous slider needles jitter rapidly beneath the cart, showing infinite decimal instability.

[00:08 - 00:16] BEAT 2 — DISCRETIZATION (INFINITE TO FINITE):
Smooth camera zoom-out match-cut: the 4 jittering continuous sliders snap cleanly into 10 crisp amber notches each, folding smoothly in mid-air into an isometric translucent 3D grid cube of neat white cells (10,000 cells) with one solid red corner block labeled "TERM". The frozen tilting-right cart beams cleanly into a single glowing cobalt cell inside the cube, lighting up a crisp bold tag: "5595".

[00:16 - 00:24] BEAT 3 — UNIFORM SAMPLING (500K EXPERIENCE):
The grid tilts gently as luminous blue and amber particles burst evenly across every cell in fast graceful waves, feeding directly into a sleek horizontal table sweeping left-to-right. Raw rows compress through a bright glowing gate into ultra-clean 4-column discrete rows "(s, a, r, s')". Whenever a tiny silhouette pole falls, its destination flashes clean soft red: "TERM". A crisp pill badge locks in at bottom: "500K SAMPLES".

[00:24 - 00:32] BEAT 4 — SPARSE EMPIRICAL MDP (WORLD MODEL):
The table rows dissolve and fold effortlessly into two floating translucent square probability matrices stacked in 3D (left action blue, right action amber)—99.93% pure empty white space, with row "5595" glowing gently and lighting up only 5 crisp blue probability dots plus the red "TERM" corner. Beside it stands a sleek slim 2D vertical reward strip glowing "+1" with a red "0" base. Clean minimal label below: "SPARSE MDP · CSR".

[00:32 - 00:42] BEAT 5 — OFFLINE DYNAMIC PROGRAMMING (THE BRAIN):
Camera glides gracefully into the silent offline solver. A serene wave of amber-to-emerald light ripples repeatedly across the entire grid cube as values converge smoothly (Bellman wave). Zoom smoothly into our hero cell "5595": two minimalist vertical bars rise side-by-side—a shorter muted gray bar on the left labeled "26.0" and a tall vibrant emerald bar on the right labeled "47.7" with a crisp checkmark. The left bar fades away; the emerald bar snaps into one clean bold right-arrow tile: "π*[5595] →".

[00:42 - 00:50] BEAT 6 — O(1) REAL PLAY (THE PAYOFF):
Seamless match-cut back to the real CartPole at the exact tilting-right crisis moment. Above the cart, a tiny crisp chip flashes "5595 →" in emerald; the cart glides smoothly and decisively right, effortlessly catching the pole upright and balancing it with calm, fluid grace. A clean tabular counter climbs swiftly past "329" to a glowing emerald "500". Final calm hero end-frame with generous white space: the balanced CartPole centered above two ultra-clean minimal stats—"14.8× RANDOM" and "0 FALLS".

STRICT NEGATIVE RULES:
No messy text, no sentences, no Vietnamese diacritics, no dark neon cyberpunk backgrounds, no photorealistic cluttered rooms, no watermarks, no deformed hands or faces, no jittering illegible labels. Maintain razor-sharp flat editorial vector clarity throughout all 50 seconds.
```

---

## 4. Kịch bản Voice-Over tiếng Việt khớp nhịp (50 giây)

| Mốc giờ | Nhịp | Lời đọc ngắn (đọc trực tiếp hoặc tạo TTS) |
| :---: | :--- | :--- |
| `0:00–0:08` | **1. Random Chaos** | *"Với CartPole, bấm ngẫu nhiên chỉ sống trung bình `22` bước là đổ — vì trạng thái là `4` số thực liên tục, bảng truyền thống không thể liệt kê hết."* |
| `0:08–0:16` | **2. Discretization** | *"Ta chia đều mỗi trục thành `10` khoảng để biến không gian vô hạn thành `10,000` ô rời rạc cộng `1` ô thua `TERM` — khoảnh khắc gậy nghiêng phải này gọn đúng thành ô `5595`."* |
| `0:16–0:24` | **3. Uniform Sampling** | *"Tiếp theo, ta lấy đều `500,000` bước thử nghiệm khắp không gian và nén thành bảng rời rạc `(s, a, r, s')`."* |
| `0:24–0:32` | **4. Sparse MDP** | *"Đếm tần suất từ nửa triệu mẫu đó, ta dựng được mô hình MDP thưa CSR: ở ô `5595`, bấm mỗi nút chỉ nhảy sang đúng vài ô lân cận."* |
| `0:32–0:42` | **5. Offline DP** | *"Đưa mô hình vào giải Dynamic Programming hoàn toàn offline: tại ô `5595`, đẩy phải đạt `47.7` áp đảo đẩy trái `26.0` nên hệ thống chốt luôn `π*[5595] = Đẩy phải`."* |
| `0:42–0:50` | **6. O(1) Real Play** | *"Ra chơi thật, agent chỉ việc tra bảng `π*` trong `O(1)` — giữ gậy đứng vững không ván nào đổ, đạt trung bình `329` điểm, gấp `14.8` lần Random và chạm mốc `500`."* |

---

## 5. Mẹo tách clip khi công cụ giới hạn `8–15s`

Nếu công cụ tạo video không hỗ trợ gen liền `50s`, giữ cố định 2 khối **`STYLE & CINEMATOGRAPHY`** + **`RUNNING HERO ANCHOR`** (ở đầu) và **`STRICT NEGATIVE RULES`** (ở cuối), rồi thay lần lượt từng đoạn **`[00:xx - 00:xx] BEAT 1..6`** để tạo 6 clip `8–10s` đồng bộ phong cách và ghép nối trực tiếp.
