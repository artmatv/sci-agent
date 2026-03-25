from langchain_core.tools import tool

from app.core.embeddings import EmbeddingsClient
from app.core.vector_store import VectorStore


def create_search_tool(vector_store: VectorStore, embeddings_client: EmbeddingsClient):
    @tool
    def search_articles(query: str) -> str:
        """Поиск релевантных фрагментов в загруженных научных статьях.
        Используй этот инструмент для поиска информации по конкретному
        вопросу в базе статей.

        Args:
            query: Поисковый запрос на языке статьи.
        """
        query_embedding = embeddings_client.embed_query(query)

        results = vector_store.search(
            query_embedding=query_embedding,
            n_results=5,
        )

        if not results["documents"][0]:
            return "Релевантных фрагментов не найдено."

        output_parts = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            relevance = round(1 - dist, 3)
            output_parts.append(
                f"[Фрагмент {i+1}] (релевантность: {relevance})\n"
                f"Документ: {meta.get('doc_id', 'N/A')}, "
                f"чанк {meta.get('chunk_index', 'N/A')}\n"
                f"{doc}\n"
            )

        return "\n---\n".join(output_parts)

    return search_articles
