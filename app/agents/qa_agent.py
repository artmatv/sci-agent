from langgraph.prebuilt import create_react_agent

from app.core.embeddings import EmbeddingsClient
from app.core.llm import create_llm
from app.core.vector_store import VectorStore
from app.prompts.qa_prompt import QA_SYSTEM_PROMPT
from app.tools.search_tool import create_search_tool


def create_qa_agent(
    vector_store: VectorStore,
    embeddings_client: EmbeddingsClient,
    groq_api_key: str,
    model: str = "llama-3.3-70b-versatile",
):
    llm = create_llm(api_key=groq_api_key, model=model)
    search_tool = create_search_tool(vector_store, embeddings_client)

    agent = create_react_agent(
        model=llm,
        tools=[search_tool],
        state_modifier=QA_SYSTEM_PROMPT,
    )
    return agent


def run_qa(
    question: str,
    vector_store: VectorStore,
    embeddings_client: EmbeddingsClient,
    groq_api_key: str,
    model: str = "llama-3.3-70b-versatile",
) -> dict:
    agent = create_qa_agent(vector_store, embeddings_client, groq_api_key, model)
    result = agent.invoke({"messages": [("user", question)]})

    # Извлекаем финальный ответ
    messages = result.get("messages", [])
    answer = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and isinstance(msg.content, str) and msg.content:
            answer = msg.content
            break

    return {"answer": answer, "messages": messages}
