from langchain_groq import ChatGroq


def create_llm(
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0,
    max_tokens: int = 4096,
):
    return ChatGroq(
        model=model,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )
