import chromadb


class VectorStore:
    def __init__(self, persist_dir: str = "./data/chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_dir)

    def get_or_create_collection(self, name: str = "articles"):
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        doc_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None,
        collection_name: str = "articles",
    ):
        collection = self.get_or_create_collection(collection_name)
        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]

        if metadatas is None:
            metadatas = [
                {"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))
            ]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: list[float],
        collection_name: str = "articles",
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict:
        collection = self.get_or_create_collection(collection_name)
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return collection.query(**kwargs)

    def delete_document(self, doc_id: str, collection_name: str = "articles"):
        collection = self.get_or_create_collection(collection_name)
        results = collection.get(where={"doc_id": doc_id})
        if results["ids"]:
            collection.delete(ids=results["ids"])

    def get_all_doc_ids(self, collection_name: str = "articles") -> list[str]:
        collection = self.get_or_create_collection(collection_name)
        results = collection.get(include=["metadatas"])
        doc_ids = set()
        for meta in results["metadatas"]:
            if "doc_id" in meta:
                doc_ids.add(meta["doc_id"])
        return list(doc_ids)

    def get_document_text(self, doc_id: str, collection_name: str = "articles") -> str:
        collection = self.get_or_create_collection(collection_name)
        results = collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas"],
        )
        if not results["ids"]:
            return ""
        # Сортируем чанки по chunk_index
        paired = list(zip(results["documents"], results["metadatas"]))
        paired.sort(key=lambda x: x[1].get("chunk_index", 0))
        return "\n".join(doc for doc, _ in paired)
