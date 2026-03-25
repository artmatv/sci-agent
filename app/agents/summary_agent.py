from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import create_llm
from app.prompts.summary_prompt import SUMMARY_SYSTEM_PROMPT


def create_summary_chain(groq_api_key: str, model: str = "llama-3.3-70b-versatile"):
    llm = create_llm(api_key=groq_api_key, model=model)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SUMMARY_SYSTEM_PROMPT),
        ("human", "Создай аннотацию для следующей научной статьи:\n\n{text}"),
    ])

    return prompt | llm
