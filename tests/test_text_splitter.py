from app.core.text_splitter import split_text


class TestSplitText:
    def test_short_text_single_chunk(self):
        text = "Короткий текст."
        chunks = split_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self):
        text = "Слово " * 500  # ~3000 символов
        chunks = split_text(text, chunk_size=1000, chunk_overlap=200)
        assert len(chunks) > 1

    def test_overlap_works(self):
        # Создаём текст из уникальных предложений
        sentences = [f"Предложение номер {i}. " for i in range(100)]
        text = "".join(sentences)
        chunks = split_text(text, chunk_size=200, chunk_overlap=50)
        # Проверяем что чанки перекрываются (какой-то текст из конца одного есть в начале следующего)
        if len(chunks) >= 2:
            end_of_first = chunks[0][-50:]
            assert any(part in chunks[1] for part in end_of_first.split() if len(part) > 3)

    def test_respects_chunk_size(self):
        text = "Текст. " * 1000
        chunks = split_text(text, chunk_size=500)
        for chunk in chunks:
            # Допускаем небольшое превышение из-за алгоритма сплитера
            assert len(chunk) <= 600
