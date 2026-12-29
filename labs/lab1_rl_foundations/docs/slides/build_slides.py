"""Dựng slide thuyết trình Lab 1 thành MỘT file HTML mở được offline.

    python -m labs.lab1_rl_foundations.docs.slides.build_slides

- Khung trình chiếu, font và KaTeX nằm trong deck.py, template.html, fonts/, katex/.
- Code trên slide được trích từ src/ lúc build, nên luôn khớp với code thật.
- Dữ liệu hình lấy từ data.json (tạo bằng make_data.py) và experiments/.
- Nội dung từng slide nằm trong slides_content.py.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from labs.lab1_rl_foundations.docs.slides.deck import INK, INK_2, LAB, LINE, Q_COLOR, S_COLOR, render

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "LAB1_SLIDE.html"

DATA = json.loads((HERE / "data.json").read_text(encoding="utf-8"))
BENCH = json.loads((LAB / "experiments/phase3_dp/results/summary.json").read_text(encoding="utf-8"))["results"]
with (LAB / "experiments/phase2_model_audit/results/summary.csv").open(encoding="utf-8") as _file:
    AUDIT = {int(row["nb"]): row for row in csv.DictReader(_file)}


def _svg(width: int, height: int, label: str, parts: list[str], font: int = 20) -> str:
    return (f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{label}" font-size="{font}">'
            + "".join(parts) + "</svg>")


def _arrow(x1: float, y1: float, x2: float, y2: float, color: str) -> str:
    """Mũi tên ngang."""
    head = 9 if x2 > x1 else -9
    return (f'<path d="M{x1} {y1}H{x2}M{x2 - head} {y2 - 7}L{x2} {y2}L{x2 - head} {y2 + 7}" fill="none" '
            f'stroke="{color}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>')


def cartpole_picture() -> str:
    """CartPole vẽ theo hình của Gymnasium, ghi chú 4 biến trạng thái và 2 hành động."""
    return _svg(520, 430, "CartPole: xe đẩy giữ cây gậy, ghi chú x, v, θ, ω và hai hành động", [
        f'<rect x="1" y="1" width="518" height="428" rx="8" fill="#fff" stroke="{LINE}" stroke-width="2"/>',
        f'<path d="M20 330H500" stroke="{INK}" stroke-width="2"/>',
        f'<path d="M50 300V350M470 300V350" stroke="#b92f30" stroke-width="4"/>',
        '<text x="50" y="378" text-anchor="middle" fill="#b92f30" font-weight="700">−2.4</text>'
        '<text x="470" y="378" text-anchor="middle" fill="#b92f30" font-weight="700">+2.4</text>',
        f'<path d="M260 306V70" stroke="{INK_2}" stroke-width="2" stroke-dasharray="6 6"/>',
        '<rect x="215" y="306" width="90" height="48" fill="#000"/>',
        '<g transform="rotate(12 260 312)"><rect x="251" y="92" width="18" height="226" fill="#ca9865"/></g>'
        '<circle cx="260" cy="312" r="8" fill="#8184cb"/>',
        f'<path d="M260 150A162 162 0 0 1 293.700 153.600" fill="none" stroke="{Q_COLOR}" stroke-width="4"/>'
        f'<text x="272" y="140" fill="{Q_COLOR}" font-weight="700" font-size="25">θ</text>',
        f'<path d="M318 86A230 230 0 0 1 352 102M341 87L352 102L334 106" fill="none" stroke="{Q_COLOR}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<text x="364" y="102" fill="{Q_COLOR}" font-weight="700" font-size="25">ω</text>',
        f'<text x="260" y="378" text-anchor="middle" fill="{Q_COLOR}" font-weight="700" font-size="25">x, v</text>',
        _arrow(205, 330, 130, 330, S_COLOR), _arrow(315, 330, 390, 330, S_COLOR),
        '<text x="160" y="314" text-anchor="middle" fill="#b84a10" font-weight="700">a = 0</text>'
        '<text x="360" y="314" text-anchor="middle" fill="#b84a10" font-weight="700">a = 1</text>',
        f'<text x="260" y="412" text-anchor="middle" fill="{INK_2}">vị trí và tốc độ của xe</text>',
    ])


def mountaincar_picture() -> str:
    """MountainCar vẽ theo đúng đường đồi của Gymnasium: y = 0.45 sin(3x) + 0.55."""
    from math import atan, cos, degrees, sin

    def px(x: float) -> float:
        return round(20 + (x + 1.2) / 1.8 * 480, 1)

    def py(x: float) -> float:
        return round(350 - (0.45 * sin(3 * x) + 0.55) * 255, 1)

    hill = " ".join(f"{px(-1.2 + i * 0.02)},{py(-1.2 + i * 0.02)}" for i in range(91))
    x = -0.62
    slope = -degrees(atan(0.45 * 3 * cos(3 * x) * 255 / (480 / 1.8)))
    return _svg(520, 430, "MountainCar: xe ở thung lũng, cờ đích ở x = 0.5", [
        f'<rect x="1" y="1" width="518" height="428" rx="8" fill="#fff" stroke="{LINE}" stroke-width="2"/>',
        f'<polyline points="{hill}" fill="none" stroke="{INK}" stroke-width="3"/>',
        f'<path d="M{px(.5)} {py(.5)}V{py(.5) - 52}" stroke="{INK}" stroke-width="3"/>'
        f'<path d="M{px(.5)} {py(.5) - 52}l28 9l-28 9z" fill="#c9b800"/>',
        f'<text x="{px(.5) - 12}" y="{py(.5) - 34}" text-anchor="end" fill="#006c10" font-weight="700">đích x = 0.5</text>',
        f'<g transform="translate({px(x)} {py(x)}) rotate({slope:.1f})"><rect x="-26" y="-32" width="52" height="22" fill="#000"/>'
        '<circle cx="-14" cy="-9" r="9" fill="#808080"/><circle cx="14" cy="-9" r="9" fill="#808080"/></g>',
        f'<text x="{px(x)}" y="{py(x) - 52}" text-anchor="middle" fill="{Q_COLOR}" font-weight="700" font-size="25">x, v</text>',
        f'<text x="20" y="392" fill="{INK_2}">−1.2</text><text x="500" y="392" text-anchor="end" fill="{INK_2}">0.6</text>'
        f'<text x="260" y="392" text-anchor="middle" fill="{INK_2}">vị trí x</text>',
    ])


def policy_map(annotate: bool = True) -> str:
    """Lát cắt 10 x 10 của policy: góc gậy θ (ngang), tốc độ góc ω (dọc). Mũi tên = hướng đẩy, màu = V."""
    values, policy, size = DATA["dp"]["slice_V"], DATA["dp"]["slice_policy"], 60
    high = max(map(max, values))
    left, bottom = (80, 70) if annotate else (0, 0)
    out = []
    for w in range(10):
        for t in range(10):
            x, y = left + t * size, (9 - w) * size
            share = 0.04 + 0.62 * values[w][t] / high
            rgb = ",".join(str(round(255 + (channel - 255) * share)) for channel in (0x1F, 0x6F, 0xC9))
            turn = 0 if policy[w][t] else 180
            out.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="rgb({rgb})" stroke="#a9bfca" stroke-width="1.5"/>'
                       f'<path d="M-15 0H14M4 -11L15 0L4 11" transform="translate({x + 30} {y + 30}) rotate({turn})" fill="none" '
                       f'stroke="{INK}" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>')
    if annotate:
        for i, text in ((0, "−12°"), (5, "0°"), (10, "+12°")):
            out.append(f'<text x="{left + i * size}" y="628" text-anchor="middle" fill="{INK_2}">{text}</text>')
        for i, text in ((0, "−3"), (5, "0"), (10, "+3")):
            out.append(f'<text x="{left - 10}" y="{max(18, 600 - i * size + 6)}" text-anchor="end" fill="{INK_2}">{text}</text>')
        out.append(f'<text x="{left + 300}" y="660" text-anchor="middle" fill="{INK}" font-weight="600">Góc gậy θ</text>'
                   f'<text transform="translate(22 300) rotate(-90)" text-anchor="middle" fill="{INK}" font-weight="600">Tốc độ góc ω (rad/s)</text>')
    return _svg(left + 602, 600 + bottom, "Policy DP theo góc gậy và tốc độ góc", out, 21)


def episode_dots() -> str:
    """Mỗi chấm là một ván trong 100 ván đánh giá; gạch dọc là trung bình."""
    rows = [("Random", DATA["random_eval"]["returns"], INK_2), ("DP", DATA["dp"]["returns"], Q_COLOR)]

    def px(value: float) -> float:
        return round(110 + value / 500 * 740, 1)

    out = []
    for tick in range(0, 501, 100):
        out.append(f'<path d="M{px(tick)} 10V400" stroke="{LINE}"/><text x="{px(tick)}" y="430" text-anchor="middle" fill="{INK_2}">{tick}</text>')
    for row, (name, returns, color) in enumerate(rows):
        middle, stacks = 115 + row * 190, {}
        for value in sorted(returns):  # chấm trùng chỗ thì xếp chồng đối xứng quanh trục
            slot = round(value / 6)
            stacks[slot] = stacks.get(slot, 0) + 1
            order = stacks[slot]
            offset = (order // 2) * 7 * (1 if order % 2 else -1)
            out.append(f'<circle cx="{px(min(500, slot * 6))}" cy="{middle + offset}" r="3.7" fill="{color}" opacity=".75"/>')
        mean = sum(returns) / len(returns)
        out.append(f'<text x="96" y="{middle + 7}" text-anchor="end" font-weight="700" fill="{INK}">{name}</text>'
                   f'<path d="M{px(mean)} {middle - 92}V{middle + 88}" stroke="{S_COLOR}" stroke-width="4"/>'
                   f'<text x="{px(mean) + 10}" y="{middle - 76}" font-weight="700" fill="#b84a10">TB {mean:.1f}</text>')
    out.append(f'<text x="480" y="462" text-anchor="middle" fill="{INK_2}">Tổng reward của một ván (tối đa 500)</text>')
    return _svg(880, 470, "Reward từng ván của Random và DP", out, 21)


def main() -> None:
    from labs.lab1_rl_foundations.docs.slides.slides_content import SLIDES
    render(SLIDES, OUTPUT, "Lab 1: Nền tảng Reinforcement Learning")


if __name__ == "__main__":
    main()
