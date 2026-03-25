from app.tools.style_checker import check_scientific_style


class TestStyleChecker:
    def test_detects_informal_language(self):
        text = "Ну короче, мы провели исследование и типа получили результаты."
        result = check_scientific_style.invoke({"text": text})
        assert "стилистических замечаний" in result
        assert "короче" in result.lower() or "разговорн" in result.lower()

    def test_detects_first_person(self):
        text = "Я считаю, что данный метод является наиболее эффективным."
        result = check_scientific_style.invoke({"text": text})
        assert "первое лицо" in result.lower() or "замечаний" in result

    def test_detects_weak_claims(self):
        text = "Очевидно, что все знают о преимуществах данного подхода."
        result = check_scientific_style.invoke({"text": text})
        assert "замечаний" in result

    def test_clean_text_passes(self):
        text = (
            "Исследование проведено методом сравнительного анализа. "
            "Результаты свидетельствуют о статистически значимой корреляции "
            "между рассматриваемыми параметрами."
        )
        result = check_scientific_style.invoke({"text": text})
        assert "не обнаружено" in result.lower()
