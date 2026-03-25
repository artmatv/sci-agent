from langchain_core.tools import tool


@tool
def extract_metadata(text: str) -> str:
    """Извлечение метаданных из текста научной статьи: предполагаемые авторы,
    ключевые слова из первого абзаца, приблизительный объём.

    Args:
        text: Полный текст статьи.
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    title = lines[0] if lines else "Не определён"
    word_count = len(text.split())

    # Heuristic: ищем строки с «@» или паттерны типа «Иванов И.И.»
    import re
    author_candidates = []
    for line in lines[:20]:
        if re.search(r"[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\.\s*[А-ЯЁ]?\.", line):
            author_candidates.append(line)
        if "@" in line:
            author_candidates.append(line)

    authors = "; ".join(author_candidates[:5]) if author_candidates else "Не определены"

    return (
        f"Заголовок (предполагаемый): {title}\n"
        f"Авторы (предполагаемые): {authors}\n"
        f"Объём: ~{word_count} слов\n"
        f"Абзацев: {len(lines)}"
    )
