from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import create_llm
from app.prompts.review_prompt import REVIEW_SYSTEM_PROMPT
from app.tools.style_checker import check_scientific_style


def create_review_chain(groq_api_key: str, model: str = "llama-3.3-70b-versatile"):
    """Двухэтапная рецензия: сначала rule-based проверка стиля, потом LLM-анализ."""
    llm = create_llm(api_key=groq_api_key, model=model)

    prompt = ChatPromptTemplate.from_messages([
        ("system", REVIEW_SYSTEM_PROMPT),
        ("human",
         "Проверь следующий текст научной статьи:\n\n{text}\n\n"
         "--- Результат автоматической проверки стиля ---\n{style_check}"),
    ])

    return prompt | llm


def review_text(text: str, groq_api_key: str, model: str = "llama-3.3-70b-versatile") -> str:
    """Полный pipeline рецензирования."""
    # 1. Rule-based проверка
    style_result = check_scientific_style.invoke({"text": text})

    # 2. LLM-анализ с учётом результатов проверки
    chain = create_review_chain(groq_api_key, model)
    result = chain.invoke({"text": text, "style_check": style_result})

    return result.content
