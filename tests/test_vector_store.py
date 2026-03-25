import tempfile
import shutil

from app.core.vector_store import VectorStore


class TestVectorStore:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.store = VectorStore(persist_dir=self.temp_dir)

    def teardown_method(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_and_search(self):
        # Простые эмбеддинги для теста (размерность 3)
        chunks = ["chunk one", "chunk two", "chunk three"]
        embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

        self.store.add_documents(
            doc_id="test-doc",
            chunks=chunks,
            embeddings=embeddings,
        )

        results = self.store.search(
            query_embedding=[1.0, 0.0, 0.0],
            n_results=2,
        )

        assert len(results["documents"][0]) == 2
        assert results["documents"][0][0] == "chunk one"

    def test_delete_document(self):
        chunks = ["data"]
        embeddings = [[1.0, 0.0, 0.0]]

        self.store.add_documents(doc_id="to-delete", chunks=chunks, embeddings=embeddings)
        self.store.delete_document("to-delete")

        results = self.store.search(query_embedding=[1.0, 0.0, 0.0], n_results=5)
        assert len(results["documents"][0]) == 0

    def test_get_all_doc_ids(self):
        self.store.add_documents(
            doc_id="doc-a", chunks=["a"], embeddings=[[1.0, 0.0, 0.0]],
        )
        self.store.add_documents(
            doc_id="doc-b", chunks=["b"], embeddings=[[0.0, 1.0, 0.0]],
        )

        ids = self.store.get_all_doc_ids()
        assert set(ids) == {"doc-a", "doc-b"}

    def test_get_document_text(self):
        chunks = ["first chunk", "second chunk"]
        embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

        self.store.add_documents(doc_id="doc-x", chunks=chunks, embeddings=embeddings)
        text = self.store.get_document_text("doc-x")

        assert "first chunk" in text
        assert "second chunk" in text
