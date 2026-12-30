"""Kiểm tra slide: file HTML khớp với code và số liệu hiện tại, và mở được offline."""

import re

from labs.lab1_rl_foundations.docs.slides import build_slides


def test_committed_deck_is_up_to_date_and_offline(tmp_path, monkeypatch):
    committed = build_slides.OUTPUT.read_text(encoding="utf-8")
    monkeypatch.setattr(build_slides, "OUTPUT", tmp_path / "deck.html")
    build_slides.main()
    assert (tmp_path / "deck.html").read_text(encoding="utf-8") == committed, "Hãy chạy lại build_slides"
    assert not re.search(r"(?:src|href)=[\"']?https?://|url\(https?://", committed)


def test_deck_follows_assignment_order_with_notes():
    from labs.lab1_rl_foundations.docs.slides.slides_content import SLIDES
    sections = list(dict.fromkeys(slide[0] for slide in SLIDES))
    assert sections == ["Môi trường", "Random Agent", "MDP", "Rời rạc hóa", "Ước lượng", "DP", "Đánh giá", "Phân tích"]
    assert all(slide[2].strip() for slide in SLIDES), "slide nào cũng cần ghi chú người nói"
