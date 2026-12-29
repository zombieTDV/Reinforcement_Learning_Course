"""Dựng slide thuyết trình Lab 2 thành MỘT file HTML mở được offline.

    python -m labs.lab2_single_agent_rl.docs.slides.build_slides

- Code trên slide được trích từ src/ lúc build, nên luôn khớp với code thật.
- Số liệu lấy từ experiments/lab2_td_control/results/summary.json.
- Đường học lấy từ curves.json (trung bình 5 seed, cùng cấu hình và seed với báo cáo).
- Công thức viết bằng LaTeX qua tex(), hiển thị bằng KaTeX nhúng sẵn (thư mục katex/).
- Nội dung từng slide nằm trong slides_content.py; khung trình chiếu nằm trong template.html.
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
OUTPUT = HERE.parent / "FINAL_REPORT_SLIDE.html"

Q_COLOR, S_COLOR, INK, INK_2, LINE = "#1f6fc9", "#f47230", "#10222c", "#475b66", "#c9d7de"
SUMMARY = json.loads((LAB / "experiments/lab2_td_control/results/summary.json").read_text())
CURVES = json.loads((HERE / "curves.json").read_text())
with np.load(LAB / "demo/best_q_tables.npz") as _tables:
    Q_TABLES = {name: _tables[name] for name in _tables.files}

UNICODE_RANGES = {
    "latin": "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, U+2000-206F, U+20AC, U+2122, U+2190-2193, U+2212, U+2215",
    "vietnamese": "U+0102-0103, U+0110-0111, U+0128-0129, U+0168-0169, U+01A0-01A1, U+01AF-01B0, U+0300-0301, U+0303-0304, U+0308-0309, U+0323, U+0329, U+1EA0-1EF9, U+20AB",
    "greek": "U+0370-03FF",
}


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def font_faces() -> str:
    faces = []
    for family, slug, weights in (("Commissioner", "commissioner", (400, 600, 700)),
                                  ("JetBrains Mono", "jetbrains-mono", (400, 700))):
        for weight in weights:
            for subset, unicode_range in UNICODE_RANGES.items():
                uri = data_uri(HERE / f"fonts/{slug}-{subset}-{weight}-normal.woff2", "font/woff2")
                faces.append(f'@font-face{{font-family:"{family}";font-weight:{weight};'
                             f'src:url({uri}) format("woff2");unicode-range:{unicode_range}}}')
    return "\n".join(faces)


def katex_css() -> str:
    """CSS của KaTeX với font woff2 nhúng thẳng vào file, để mở được offline."""
    css = (HERE / "katex/katex.min.css").read_text()
    return re.sub(r"src:url\(fonts/([\w-]+\.woff2)\)[^}]*",
                  lambda m: f'src:url({data_uri(HERE / "katex" / m.group(1), "font/woff2")}) format("woff2")', css)


def tex(latex: str, display: bool = False) -> str:
    """Công thức LaTeX. Trình duyệt dựng hình bằng KaTeX khi mở slide."""
    return f'<span class="tex{" d" if display else ""}">{html.escape(latex)}</span>'


# =============================================================================
# Code: trích từ file nguồn, bỏ docstring, tô màu cú pháp
# =============================================================================

TOKEN = re.compile(
    r"(?P<m>#.*)|(?P<t>\"[^\"]*\"|'[^']*')"
    r"|(?P<k>\b(?:def|return|if|else|elif|for|while|in|not|and|or|break|True|False|None|import|from)\b)"
    r"|(?P<n>\b\d[\d_.]*\b)")


def highlight(line: str) -> str:
    parts, last = [], 0
    for match in TOKEN.finditer(line):
        parts.append(html.escape(line[last:match.start()]))
        parts.append(f'<span class="{match.lastgroup}">{html.escape(match.group())}</span>')
        last = match.end()
    return "".join(parts) + html.escape(line[last:])


def code(file: str, *ranges: tuple[str, str], hit: tuple[str, ...] = (), skip: tuple[str, ...] = ()) -> str:
    """Trích các đoạn [dòng chứa start … dòng chứa end] của src/<file>.

    hit: tô nền dòng chứa chuỗi này. skip: bỏ dòng chứa chuỗi này (thay cả cụm bằng "...").
    """
    source = (LAB / "src" / file).read_text()
    source = re.sub(r'\n +"""(?:.|\n)*?"""', "", source)  # docstring của hàm
    lines, chunks = source.splitlines(), []
    for start, end in ranges:
        first = next(i for i, line in enumerate(lines) if start in line)
        last = next(i for i in range(first, len(lines)) if end in lines[i])
        chunk = []
        for line in lines[first:last + 1]:
            if line.lstrip().startswith("#"):  # lời giải thích đã nằm trên slide
                continue
            line = re.sub(r"\s{2,}#.*$", "", line)
            if not line.strip() and (not chunk or not chunk[-1].strip()):
                continue
            if any(text in line for text in skip):
                indent = line[:len(line) - len(line.lstrip())]
                if not chunk or chunk[-1].strip() != "...":
                    chunk.append(indent + "...")
            else:
                chunk.append(line)
        indent = min(len(line) - len(line.lstrip()) for line in chunk if line.strip())
        chunks.append([line[indent:] for line in chunk])
    flat = [line for i, chunk in enumerate(chunks) for line in ([""] if i else []) + chunk]
    for text in hit:
        assert any(text in line for line in flat), f"không thấy {text!r} trong {file}"
    return code_box(f"src/{file}", flat, hit)


def code_box(title: str, lines: list[str], hit: tuple[str, ...] = ()) -> str:
    """Khung code. Dùng trực tiếp cho code không nằm trong src/ (ví dụ, code của Gymnasium)."""
    rows = "".join(f'<span class="l{" hit" if any(h in line for h in hit) else ""}">'
                   f'{highlight(line) or " "}</span>' for line in lines)
    return f'<div class="code"><div class="src">{title}</div><pre>{rows}</pre></div>'


# =============================================================================
# Hình: vẽ SVG trực tiếp để chữ nét khi chiếu
# =============================================================================

def line_chart(series: list[dict], *, x_max: float, y_range: tuple[float, float], y_ticks: list,
               y_format, label: str, x_ticks: list | None = None, width: int = 900, height: int = 500,
               reference: tuple[float, str] | None = None) -> str:
    """series: [{name, color, x, y, sd?, label_dy?}]. Tên được ghi ngay cuối đường."""
    left, right, top, bottom = 78, 158, 16, 62
    low, high = y_range

    def px(x: float) -> float:
        return round(left + x / x_max * (width - left - right), 1)

    def py(y: float) -> float:
        return round(top + (high - min(high, max(low, y))) / (high - low) * (height - top - bottom), 1)

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}" font-size="21">']
    for tick in y_ticks:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(tick)}" y2="{py(tick)}" stroke="{LINE}"/>'
                   f'<text x="{left - 12}" y="{py(tick) + 7}" text-anchor="end" fill="{INK_2}">{y_format(tick)}</text>')
    for tick in x_ticks or [0, x_max / 2, x_max]:
        out.append(f'<text x="{px(tick)}" y="{height - bottom + 30}" text-anchor="middle" fill="{INK_2}">'
                   f'{int(tick):,}</text>'.replace(",", " "))
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 4}" text-anchor="middle" fill="{INK_2}">Episode</text>')
    if reference:
        value, text = reference
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{py(value)}" y2="{py(value)}" stroke="{INK}" '
                   f'stroke-width="1.5" stroke-dasharray="7 6"/><text x="{left + 10}" y="{py(value) - 10}" fill="{INK}">{text}</text>')
    for item in series:
        xs, ys, sd = item["x"], item["y"], item.get("sd")
        if sd:
            upper = [f"{px(x)},{py(y + d)}" for x, y, d in zip(xs, ys, sd)]
            lower = [f"{px(x)},{py(y - d)}" for x, y, d in zip(xs, ys, sd)]
            out.append(f'<polygon points="{" ".join(upper + lower[::-1])}" fill="{item["color"]}" opacity=".16"/>')
    for item in series:
        points = " ".join(f"{px(x)},{py(y)}" for x, y in zip(item["x"], item["y"]))
        out.append(f'<polyline points="{points}" fill="none" stroke="{item["color"]}" stroke-width="3" stroke-linejoin="round"/>')
        end_y = py(float(np.mean(item["y"][-5:]))) + 7 + item.get("label_dy", 0)
        out.append(f'<line x1="{width - right + 10}" x2="{width - right + 28}" y1="{end_y - 7}" y2="{end_y - 7}" '
                   f'stroke="{item["color"]}" stroke-width="5"/><text x="{width - right + 34}" y="{end_y}" '
                   f'fill="{INK}" font-weight="600">{item["name"]}</text>')
    return "".join(out) + "</svg>"


def curve(key: str, name: str, color: str, *, error: bool = False, band: bool = True, label_dy: int = 0) -> dict:
    data = CURVES[key]
    x, y, sd = (data["ex"], data["ey"], data["esd"]) if error else (data["x"], data["y"], data["sd"])
    return {"name": name, "color": color, "x": x, "y": y, "sd": sd if band else None, "label_dy": label_dy}


def percent(value: float) -> str:
    return f"{value * 100:.0f}%"


LAKE_TURN = (180, 90, 0, 270)     # LEFT, DOWN, RIGHT, UP
CLIFF_TURN = (270, 0, 90, 180)    # UP, RIGHT, DOWN, LEFT


def board(cells: str, columns: int, q_table: np.ndarray | None = None, turns: tuple = LAKE_TURN,
          paths: list[dict] = (), arrows: bool = True, label: str = "Bản đồ", start_label: str = "START") -> str:
    """Vẽ bản đồ: màu = max Q, mũi tên = hành động tốt nhất, paths = các đường đi."""
    size, rows = 100, len(cells) // columns
    out = [f'<svg viewBox="-2 -2 {columns * size + 4} {rows * size + 4}" role="img" aria-label="{html.escape(label)}">']
    best = q_table.max(axis=1) if q_table is not None else None
    if best is not None:
        walkable = [best[i] for i, kind in enumerate(cells) if kind in "SF"]
        low, high = min(walkable), max(walkable)
    labels = []  # chữ và mũi tên vẽ sau cùng để đường đi không che mất
    for i, kind in enumerate(cells):
        x, y = i % columns * size, i // columns * size
        fill, text, ink = "#ffffff", "", "#ffffff"
        if kind in "HC":
            fill, text = "#0c3144", "HỐ" if kind == "H" else "VỰC"
        elif kind == "G":
            fill, text = "#006c10", "GOAL"
        elif best is not None:
            share = 0.04 + 0.5 * (best[i] - low) / (high - low)
            mix = [round(255 + (channel - 255) * share) for channel in (0x1F, 0x6F, 0xC9)]
            fill = f"rgb({mix[0]},{mix[1]},{mix[2]})"
        out.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="{fill}" stroke="#a9bfca" stroke-width="2"/>')
        if kind == "S" and not (arrows and best is not None):
            text, ink = start_label, INK
        if text:
            baseline = 90 if paths and not (arrows and best is not None) and kind in "SG" else 58
            labels.append(f'<text x="{x + 50}" y="{y + baseline}" text-anchor="middle" font-size="24" font-weight="700" fill="{ink}">{text}</text>')
        elif arrows and best is not None and q_table[i].any():
            labels.append(f'<path d="M-24 0H22M6 -17L23 0L6 17" transform="translate({x + 50} {y + 50}) '
                       f'rotate({turns[int(q_table[i].argmax())]})" fill="none" stroke="{INK}" stroke-width="5" '
                       f'stroke-linecap="round" stroke-linejoin="round"/>')
    for path in paths:
        offset = path.get("offset", 0)
        points = " ".join(f"{s % columns * size + 50 + offset},{s // columns * size + 50 + offset}" for s in path["states"])
        out.append(f'<polyline points="{points}" fill="none" stroke="{path["color"]}" stroke-width="10" '
                   f'stroke-linejoin="round" stroke-linecap="round" opacity="{path.get("opacity", 1)}"/>')
    return "".join(out + labels) + "</svg>"


def lake_picture() -> str:
    """Hình FrozenLake 4x4 trong đề Lab 2, ghi thêm số thứ tự trạng thái ở góc mỗi ô."""
    out = ['<svg viewBox="0 0 256 256" role="img" aria-label="FrozenLake 4x4: nhân vật ở ô 0, hố ở ô 5, 7, 11, 12, đích ở ô 15">'
           f'<image href="{data_uri(HERE / "frozenlake.png", "image/png")}" width="256" height="256" style="image-rendering:pixelated"/>']
    for state in range(16):
        x, y = state % 4 * 64, state // 4 * 64
        out.append(f'<rect x="{x + 2}" y="{y + 2}" width="19" height="15" rx="3" fill="#fff" stroke="{LINE}"/>'
                   f'<text x="{x + 11.5}" y="{y + 13.5}" text-anchor="middle" font-size="12" font-weight="700" fill="{INK}">{state}</text>')
    return "".join(out) + "</svg>"


def main() -> None:
    from labs.lab2_single_agent_rl.docs.slides.slides_content import SLIDES
    sections = []
    for section, body, notes, *extra in SLIDES:
        # Giữ số như "20 000" trên cùng một dòng (chỉ sửa phần chữ, không đụng thuộc tính SVG).
        body = re.sub(r">[^<]+", lambda m: re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", m.group()), body)
        class_name = " ".join(["slide", *extra])
        paragraphs = "".join(f"<p>{line.strip()}</p>" for line in notes.strip().split("\n") if line.strip())
        sections.append(f'<section class="{class_name}" data-section="{section}">\n{body.strip()}\n'
                        f'<aside>{paragraphs}</aside>\n</section>')
    page = (HERE / "template.html").read_text()
    page = page.replace("@@FONTS@@", font_faces() + katex_css())
    page = page.replace("@@KATEX@@", (HERE / "katex/katex.min.js").read_text()).replace("@@SLIDES@@", "\n".join(sections))
    OUTPUT.write_text(page)
    print(f"{OUTPUT}  ({len(SLIDES)} slide, {OUTPUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
