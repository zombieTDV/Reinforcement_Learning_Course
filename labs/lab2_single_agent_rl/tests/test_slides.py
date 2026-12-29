"""Kiểm tra slide: file HTML khớp với code và số liệu hiện tại, và mở được offline."""

import re

from labs.lab2_single_agent_rl.docs.slides import build_slides


def test_committed_deck_is_up_to_date_and_offline(tmp_path, monkeypatch):
    committed = build_slides.OUTPUT.read_text()
    monkeypatch.setattr(build_slides, "OUTPUT", tmp_path / "deck.html")
    build_slides.main()
    assert (tmp_path / "deck.html").read_text() == committed, "Hãy chạy lại build_slides"
    assert not re.search(r"(?:src|href)=[\"']?https?://|url\(https?://", committed)


def test_deck_covers_every_question():
    from labs.lab2_single_agent_rl.docs.slides.slides_content import SLIDES
    sections = {slide[0] for slide in SLIDES}
    assert {"Bài 1", "Bài 2", "Câu 1", "Câu 2", "Câu 3", "Câu 4", "Câu 5"} <= sections
    assert all(slide[2].strip() for slide in SLIDES), "slide nào cũng cần ghi chú người nói"
