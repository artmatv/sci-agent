from sentence_transformers import SentenceTransformer


class EmbeddingsClient:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # multilingual-e5 рекомендует префикс "passage: " для документов
        prefixed = [f"passage: {t}" for t in texts]
        embeddings = self.model.encode(prefixed, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        # multilingual-e5 рекомендует префикс "query: " для запросов
        embedding = self.model.encode(f"query: {query}", normalize_embeddings=True)
        return embedding.tolist()
