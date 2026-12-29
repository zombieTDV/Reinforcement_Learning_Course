# Infographic Workflow Templates & Verification Snippets (`TEMPLATES.md`)

- **Motivation/Background**: Keeps [SKILL.md](../SKILL.md) concise under progressive disclosure while giving agents exact copy-paste prompt skeletons, `CONTENT.md` Draft/Active templates, and verification commands validated in Lab 1.
- **Purpose**: Provide ready-to-use templates for Phase 1 prompt drafting and Phase 2 image verification, `CONTENT.md` activation, and HTML Base64 slide embedding.
- **Overview Pipeline**: `Prompt Skeleton (Style Lock)` → `Phase 1 Draft CONTENT.md` → `Phase 2 Active CONTENT.md` → `HTML Base64 Embed & Integrity Check`.
- **Detailed Plan**: §1 Prompt Skeleton & Style Lock · §2 Phase 1 Draft `CONTENT.md` Template · §3 Phase 2 Active `CONTENT.md` Template · §4 Phase 2 Verification & Base64 Embedding Snippets.
- **References**: [SKILL.md](../SKILL.md), [MD_CONVENTION.md](../../../../agents/rules/MD_CONVENTION.md), [SAMPLE_OUTPUT/CONTENT.md](../../../../labs/lab1_rl_foundations/docs/infographic/SAMPLE_OUTPUT/CONTENT.md), [DP_OUTPUT/CONTENT.md](../../../../labs/lab1_rl_foundations/docs/infographic/DP_OUTPUT/CONTENT.md), [MDP_result/CONTENT.md](../../../../labs/lab1_rl_foundations/docs/infographic/MDP_result/CONTENT.md).
- **Created**: 2026-12-28T11:38:33+07:00
- **Last Updated**: 2026-12-28T11:38:33+07:00

`[STATUS: ACTIVE]`

---

## 1. Reusable Prompt Skeleton (16:9 Flat Editorial Vector)

Use **2 or 3 cards max** per image. Replace bracketed placeholders with short
ASCII/English/math labels (`6–10` labels total per image) and **one concrete
running example**.

```text
Clean modern flat vector technical infographic, 16:9 widescreen landscape, pure light slate background (#F8FAFC), <2 or 3> equal rounded white cards arranged left to right connected by bold directional arrows, subtle soft drop shadows, crisp geometric sans-serif bold typography, minimal text only, high readability, matching minimalist textbook diagram style.

Card 1 (cobalt blue #2563EB header "1. <SHORT TITLE>"): <Simple flat geometric visual — table / matrix / grid / mini bar chart — anchored to ONE concrete example like row k or state 5595>, bold pill badge at bottom: "<SHORT SHAPE OR COUNT>".

Bold arrow pointing right with tiny pill label "<SHORT OP>".

Card 2 (warm amber #D97706 header "2. <SHORT TITLE>"): <Clean visual showing the transformation or intermediate structure; highlight any terminal/error cell in soft red #DC2626 labeled "TERM" or "True">, bold pill badge at bottom: "<SHORT SHAPE OR FORMULA>".

[Optional — omit for 2-card layouts]
Bold arrow pointing right with tiny pill label "<SHORT OP>".

Card 3 (emerald green #059669 header "3. <SHORT TITLE>"): <Final output / optimal choice / compression win visual with green highlight or checkmark>, bold pill badge at bottom: "<KEY RESULT BADGE>".

Strict rules: Use ONLY the exact short English/math labels above. NO paragraphs, NO Vietnamese text, NO dense decimal arrays, NO code snippets, NO watermarks, generous white space, ultra-crisp flat editorial vector style.
```

### Multi-Image Series Planning Table (When Pipeline > 3 Stages)

Split into 2–3 images sharing the exact Style Lock above and present a compact
plan before writing the draft prompts:

| # | Target Filename (`snake_case`) | Cards (Left → Right) | Concrete Anchor |
| :-: | :--- | :--- | :--- |
| 1 | `01_<stage_a>.png` | Card 1 → Card 2 → Card 3 | e.g., `obs -> 5595 -> 500K` |
| 2 | `02_<stage_b>.png` | Card 1 → Card 2 → Card 3 | e.g., `CSR -> VI/PI -> π*[5595]=1` |
| 3 | `03_<stage_c>.png` | Card 1 → Card 2 → Card 3 | e.g., `obs -> O(1) -> 329.2` |

---

## 2. Phase 1 — Draft `CONTENT.md` Template (Prompt-Only)

Create `<lab>/docs/infographic/<TOPIC>/CONTENT.md` immediately with **prompt
only** so the folder is ready for the user to drop `img.png`:

```markdown
# Infographic <Short Topic Name> (`CONTENT.md`)

`[STATUS: DRAFT]` — Đã tạo sẵn folder để dán ảnh **`img.png`** sau khi gen xong.

- **Lưu ảnh tại**: `img.png` (cùng thư mục với file này)
- **Tỷ lệ khuyến nghị**: `16:9` (landscape) — GPT Image / Ideogram 3.0 / Imagen 3 / Recraft V3

## Prompt chuẩn copy

```text
<PASTE CLEAN MINIMAL-TEXT PROMPT HERE>
```
```

---

## 3. Phase 2 — Active `CONTENT.md` Template (Post-Image)

After visually verifying `img.png`, replace the draft with the complete active
record (compliant with `agents/rules/MD_CONVENTION.md`):

```markdown
# Infographic <Topic Title> (`CONTENT.md`)

- **Motivation/Background**: <1–2 sentences: why this visual removes confusion>.
- **Purpose**: Lưu giữ ảnh [img.png](img.png) cùng lời thuyết trình ngắn (~15 giây) và bảng tóm tắt cấu trúc.
- **Overview Pipeline**: `<Card 1>` → `<Op>` → `<Card 2>` → `<Card 3>`.
- **Detailed Plan**: Ảnh Infographic · §1 Lời thuyết trình ngắn (~15 giây) · §2 Bảng tóm tắt nhanh.
- **References**: [img.png](img.png), [FINAL_REPORT_SLIDE.html](../../FINAL_REPORT_SLIDE.html), [MD_CONVENTION.md](../../../../../agents/rules/MD_CONVENTION.md).
- **Created**: YYYY-MM-DDTHH:MM:SS+07:00
- **Last Updated**: YYYY-MM-DDTHH:MM:SS+07:00

`[STATUS: ACTIVE]`

---

![<Concise alt description of the flow and key numbers>](img.png)

## 1. Lời thuyết trình ngắn (~15 giây)

> *"<2–3 câu tiếng Việt tự nhiên, ngắn gọn kiểu người thật nói trước lớp, nhắc đúng con số neo trong ảnh và kết luận chính.>"*

## 2. Tóm tắt nhanh

| Thành phần | Shape / Cấu trúc | Vai trò chính |
| :--- | :---: | :--- |
| **1. `<Stage 1>`** | `<shape>` | `<1 short phrase>` |
| **2. `<Stage 2>`** | `<shape>` | `<1 short phrase>` |
| **3. `<Stage 3>`** | `<shape>` | `<1 short phrase>` |
```

---

## 4. Phase 2 Verification & HTML Slide Embedding Snippets

### 4.1 PNG Integrity & Duplicate Hash Audit (PowerShell / Python)

Run inside the lab's `docs/infographic/` directory to catch accidental copies
(e.g., `img_1.png`) and confirm every file is a valid PNG:

```python
import hashlib
from pathlib import Path

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
root = Path("labs/<lab_dir>/docs/infographic")
seen = {}
for p in sorted(root.rglob("*.png")):
    raw = p.read_bytes()
    assert raw.startswith(PNG_MAGIC), f"Invalid PNG header: {p}"
    h = hashlib.sha256(raw).hexdigest()[:12]
    dup = f"  <-- DUPLICATE OF {seen[h]}" if h in seen else ""
    seen.setdefault(h, p)
    print(f"{h}  {len(raw):>9,} B  {p}{dup}")
```

### 4.2 Standalone HTML Slide Base64 Embed + Invariant Check

Use when embedding `img.png` into `FINAL_REPORT_SLIDE.html` so the deck remains
100% self-contained:

```python
import base64
from pathlib import Path

img_path = Path("labs/<lab_dir>/docs/infographic/<TOPIC>/img.png")
slide_path = Path("labs/<lab_dir>/docs/FINAL_REPORT_SLIDE.html")

b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
img_tag = (
    '<figure class="infographic-fig">'
    f'<img src="data:image/png;base64,{b64}" alt="<Concise alt text>" '
    'style="max-width:100%; border-radius:10px; box-shadow:0 4px 16px rgba(15,23,42,.08);">'
    '<figcaption><1-line Vietnamese caption></figcaption>'
    '</figure>'
)

# After inserting img_tag into slide_path, ALWAYS verify invariants:
html = slide_path.read_text(encoding="utf-8")
assert "$" not in html, "HTML invariant failed: found forbidden '$' character!"
assert html.count("<section") == html.count("</section>"), "Unbalanced <section> tags!"
assert html.count("<div") == html.count("</div>"), "Unbalanced <div> tags!"
assert b64[:64] in html, "Base64 image not found in slide HTML!"
print("Slide HTML invariants PASSED.")
```
