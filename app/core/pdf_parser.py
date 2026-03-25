import fitz  # PyMuPDF
from dataclasses import dataclass


@dataclass
class ParsedDocument:
    text: str
    title: str
    num_pages: int
    metadata: dict


def parse_pdf(file_path: str) -> ParsedDocument:
    doc = fitz.open(file_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text("text"))

    full_text = "\n".join(text_parts)
    title = doc.metadata.get("title", "") or _extract_title_heuristic(full_text)

    return ParsedDocument(
        text=full_text,
        title=title,
        num_pages=len(doc),
        metadata=doc.metadata,
    )


def _extract_title_heuristic(text: str) -> str:
    """Первая непустая строка как fallback для заголовка."""
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and len(stripped) > 5:
            return stripped[:200]
    return "Untitled"
