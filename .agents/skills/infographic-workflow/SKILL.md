---
name: infographic-workflow
description: >-
  End-to-end technical infographic workflow for RL and ML course labs: design
  layout splits (2-3 cards max per 16:9 image), engineer zero-typo minimal-text
  AI image prompts with a locked editorial vector palette, immediately create a
  prompt-only draft folder (`docs/infographic/<TOPIC>/CONTENT.md`) ready for
  user-dropped images, visually verify generated PNGs (typo and SHA-256
  duplicate checks), write concise human-Vietnamese ~15s speaking scripts, and
  embed verified graphics into standalone HTML slide decks (Base64 inline, zero
  `$` invariant), Markdown reports, or notebooks. Use whenever the user asks to
  "tạo infographic", "viết prompt tạo ảnh", "trực quan hóa pipeline/bảng/ma trận",
  "cập nhật ảnh vào slide/report", or drops a new PNG into `docs/infographic/`.
---

# Technical Infographic Workflow

Standardized two-phase procedure for producing crisp, typo-free technical
infographics and integrating them cleanly into slides, reports, and docs.

For copy-ready prompt skeletons, `CONTENT.md` templates, and Base64 embedding
verification commands, read [references/TEMPLATES.md](./references/TEMPLATES.md).

---

## Mode Selection

Determine which phase the user's request falls into:

- **Phase 1 — Plan & Draft Prompt Folder**: User wants to visualize a concept,
  table, matrix, tensor, or code pipeline ("prompt infographic", "trực quan hóa
  cái này", "đề xuất bố cục ảnh").
- **Phase 2 — Verify & Integrate Image**: User has generated and saved `img.png`
  (or numbered `01_*.png` files) into `docs/infographic/<TOPIC>/` and asks to
  update `CONTENT.md`, slides, reports, or notebooks.

---

## Honesty & Generation Tool Strategy

1. **Never hide tool limitations**: If an internal image-generation tool fails
   (e.g., `HTTP 503` capacity error) or mangles labels, report it transparently
   immediately — do not loop blindly or mask errors.
2. **Recommend the right generator**:
   - **External AI text-accurate tools** (best for flat vector infographics):
     **GPT Image (ChatGPT)**, **Ideogram 3.0**, **Imagen 3 / Nano Banana**, or
     **Recraft V3** at `16:9` widescreen.
   - **Deterministic code rendering** (Python `matplotlib` / `SVG` at 300 DPI):
     Offer when pixel-exact axes, real empirical curves, or exact numeric grids
     matter more than editorial illustration.

---

## Phase 1: Design Layout & Create Draft Prompt Folder

### Step 1.1 — Split Layout & Lock Scope

- **Aspect ratio**: Always `16:9` widescreen landscape.
- **Card budget**: Strictly **2–3 equal rounded white cards** per image, flowing
  **left-to-right**, joined by bold directional arrows with tiny operation pills
  (e.g., `encode (10 bins)`, `R + γP·V`, `argmax`).
- **Multi-image rule**: Never cram 5–6 pipeline stages into a single image. If a
  workflow exceeds 3 transformations, propose a **2–3 image series** sharing the
  exact same Style Lock and save target names as `01_<stage>.png`,
  `02_<stage>.png`, `03_<stage>.png`. For single-topic concepts, target
  `img.png`.

### Step 1.2 — Apply Anti-Garbled-Text Prompt Engineering

AI image models corrupt dense text and diacritics. Enforce all 5 rules strictly:

1. **Minimal text budget**: Keep **6–10 short ASCII / English / basic math
   labels** per image max (e.g., `500K ROWS`, `|A| × 10,001²`, `CSR < 1 MB`,
   `O(1) PLAY`, `0 FALLS`).
2. **Zero Vietnamese inside the prompt**: NEVER put Vietnamese diacritics, full
   sentences, paragraphs, multi-line equations, or code snippets in the image
   prompt. All Vietnamese explanations live in `CONTENT.md`, never in the PNG.
3. **Abstract dense decimals**: Replace raw numeric arrays like
   `[1.315, -0.367, 0.150, 1.184]` with compact symbols (`[4 floats]`, shape
   pills like `500,000 × 11`, or clean color bars).
4. **One concrete anchor example**: Trace **one real item** across all cards
   (e.g., row `k`, state `5595`, `TERM = 10000`, `47.68 vs 26.03 → 1`) so
   viewers visually connect shapes and values end-to-end.
5. **Apply the Visual Style Lock** (full block in
   [references/TEMPLATES.md](./references/TEMPLATES.md)):
   - Background `#F8FAFC`, rounded white cards with soft shadows, flat editorial
     vector UI style, bold geometric sans-serif typography, generous white space.
   - **4-color semantic accents**:
     - **Cobalt Blue `#2563EB`**: Input / State / Raw Data / Primary Matrix
     - **Warm Amber `#D97706`**: Transform / Intermediate / Action-Value (`Q*`)
     - **Emerald Green `#059669`**: Final Output / Optimal Policy / Win /
       Compression (`π*`, `CSR`, `0 FALLS`)
     - **Soft Red `#DC2626`**: Terminal / Error / Absorbing State (`TERM`,
       `done = True`)
   - Always close with the mandatory **Strict rules** negative block.

### Step 1.3 — Create Prompt-Only Draft Folder Immediately

Whenever producing a prompt, **always** create the target folder and draft file
immediately so the user has both a copy-ready prompt and an existing drop
location for the generated image:

- Path: `<lab>/docs/infographic/<TOPIC_NAME>/CONTENT.md`
  (use concise `UPPER_SNAKE_CASE` or existing folder naming like `SAMPLE_OUTPUT`,
  `MDP_result`, `DP_OUTPUT`, `SCRIPT_DATA_FLOW`).
- Status badge: `` `[STATUS: DRAFT]` ``.
- Content: **Prompt-only** — minimal title, target drop filename (`img.png`),
  recommended tool + `16:9` note, and the fenced copy-ready prompt block(s). Do
  NOT write long essays or premature narration in the draft file.
- Also output the fenced prompt directly in chat for instant copy-paste, and
  link the created `CONTENT.md` with a clickable `file:///` link.

---

## Phase 2: Verify Generated Image & Integrate Deliverables

Run this phase once the user drops the generated PNG(s) into the folder.

### Step 2.1 — Visual & File Integrity Audit

1. **Inspect every dropped image** using `read_file` with `ImageOptions`
   (`MediaResolution: "high"`):
   - Confirm zero typos, zero garbled characters, readable pills, correct arrows,
     and factual accuracy against the underlying code/data.
   - If any critical label is broken, report the exact defect concisely and
     provide a targeted prompt patch before embedding.
2. **Duplicate & filename check**:
   - Check the folder (and sibling `docs/infographic/*/` folders) for accidental
     duplicates like `img_1.png` using `SHA-256` hashing (snippet in
     [references/TEMPLATES.md](./references/TEMPLATES.md)).
   - Remove confirmed byte-identical duplicates cleanly and ensure no stray
     `![img_1.png](img_1.png)` links remain in any Markdown file.
   - Verify every PNG has valid magic bytes (`\x89PNG\r\n\x1a\n`).

### Step 2.2 — Upgrade `CONTENT.md` to `[STATUS: ACTIVE]`

Replace the draft `CONTENT.md` using the Active template in
[references/TEMPLATES.md](./references/TEMPLATES.md):

- Follow [agents/rules/MD_CONVENTION.md](../../../agents/rules/MD_CONVENTION.md):
  mandatory 7-field header, exact ISO-8601 `+07:00` `Created` & `Last Updated`
  timestamps, working relative links, and `` `[STATUS: ACTIVE]` ``.
- Embed `![concise descriptive alt](img.png)` immediately below the divider.
- Write a **short, natural human-Vietnamese speaking script** (`~15 giây` per
  image; `~45 giây` max for an overview — *"ngắn nhất văn con người"*, no
  robotic wall of text).
- Add **1 compact comparison/shape table** (2–5 rows max) mapping visual cards to
  real code shapes/metrics.

### Step 2.3 — Embed into Requested Deliverables Only

Strictly honor the user's scope exclusions (e.g., if the user says *"chỉ update
slide, kệ notebook"* or *"chỉ giữ slide"*, touch ONLY the requested targets):

| Target Deliverable | Embedding Rule | Mandatory Verification |
| :--- | :--- | :--- |
| **Standalone HTML Slide (`FINAL_REPORT_SLIDE.html`)** | Inline Base64 (`data:image/png;base64,...`) inside `<figure>` with short caption so the HTML remains 100% single-file portable | **Zero `$` characters** anywhere in the file; balanced `<section>` / `<div>` / `<script>` tags; valid Base64 URI |
| **Markdown Report (`FINAL_REPORT.md`, `SCRIPT_DATA_FLOW.md`)** | Relative path `infographic/<TOPIC>/img.png` + 1-line caption | Relative link resolves cleanly; `Last Updated` refreshed |
| **Jupyter Notebook (`*.ipynb`)** | Relative markdown image path (`../docs/infographic/<TOPIC>/img.png`) only when requested | Valid JSON structure |
| **Index & Tests (`INPUT_OUTPUT.md`, `tests/test_*.py`)** | Register new asset in companion index and PNG/embed assertions if present | Run `pytest` on lab test suite and confirm all tests pass |

### Step 2.4 — Final Validation Checklist

Before replying to the user:

- [ ] Image visually inspected via `read_file` — zero typos or misleading math.
- [ ] No duplicate `img_1.png` or dangling broken links in `docs/infographic/`.
- [ ] `CONTENT.md` upgraded to `[STATUS: ACTIVE]` with ~15s human-Vietnamese
      script and compact summary table.
- [ ] Only user-requested deliverables modified; standalone HTML verified for
      zero `$` characters and balanced tags.
- [ ] Existing test suite passes (if tests cover docs/slides/artifacts).
- [ ] **Do NOT run `git commit` or `git push`** unless explicitly instructed by
      the user.
