import tempfile
from pathlib import Path

import fitz  # PyMuPDF

from app.core.pdf_parser import ParsedDocument, parse_pdf, _extract_title_heuristic


def _create_test_pdf(text: str, title: str = "") -> str:
    """Создаёт временный PDF с заданным текстом."""
    path = tempfile.mktemp(suffix=".pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    if title:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


class TestParsePdf:
    def test_basic_extraction(self):
        pdf_path = _create_test_pdf("Hello, this is a test document.")
        result = parse_pdf(pdf_path)
        assert isinstance(result, ParsedDocument)
        assert "Hello" in result.text
        assert result.num_pages == 1
        Path(pdf_path).unlink()

    def test_title_from_metadata(self):
        pdf_path = _create_test_pdf("Some content", title="My Research Paper")
        result = parse_pdf(pdf_path)
        assert result.title == "My Research Paper"
        Path(pdf_path).unlink()

    def test_title_heuristic_fallback(self):
        pdf_path = _create_test_pdf("A Long Enough Title Line\nSecond line of text")
        result = parse_pdf(pdf_path)
        # Без metadata title — должен использовать heuristic
        assert len(result.title) > 0
        Path(pdf_path).unlink()

    def test_multipage(self):
        path = tempfile.mktemp(suffix=".pdf")
        doc = fitz.open()
        for i in range(3):
            page = doc.new_page()
            page.insert_text((72, 72), f"Page {i+1} content", fontsize=12)
        doc.save(path)
        doc.close()

        result = parse_pdf(path)
        assert result.num_pages == 3
        assert "Page 1" in result.text
        assert "Page 3" in result.text
        Path(path).unlink()


class TestExtractTitleHeuristic:
    def test_returns_first_long_line(self):
        text = "\n\nИсследование влияния температуры на скорость реакции\n\nАвтор: Иванов"
        title = _extract_title_heuristic(text)
        assert "Исследование" in title

    def test_returns_untitled_for_empty(self):
        assert _extract_title_heuristic("") == "Untitled"
        assert _extract_title_heuristic("\n\n\n") == "Untitled"

    def test_skips_short_lines(self):
        text = "ab\ncd\nA real title that is long enough\nmore text"
        title = _extract_title_heuristic(text)
        assert "real title" in title
