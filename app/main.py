import asyncio
import json
import logging
import re
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.agents.qa_agent import run_qa
from app.agents.review_agent import review_text as run_review
from app.agents.summary_agent import create_summary_chain
from app.config import settings
from app.core.embeddings import EmbeddingsClient
from app.core.pdf_parser import parse_pdf
from app.core.text_splitter import split_text
from app.core.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SciAgent — AI-агент редакции научного журнала",
    description="RAG-агент для работы с научными статьями: Q&A, рецензирование, аннотации",
    version="0.1.0",
)

UPLOAD_DIR = Path(settings.upload_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# --- Инициализация сервисов ---
vector_store = VectorStore(persist_dir=settings.chroma_persist_dir)
embeddings_client = EmbeddingsClient(model_name=settings.embedding_model)

# Хранилище метаданных документов (in-memory, для демо)
documents_registry: dict[str, dict] = {}


# --- Pydantic-модели ---
class AskRequest(BaseModel):
    question: str
    doc_id: str | None = None


class ReviewRequest(BaseModel):
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


class ReviewResponse(BaseModel):
    comments: str
    score: float | None = None


class SummaryResponse(BaseModel):
    abstract: str
    keywords: list[str]


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    title: str
    num_pages: int
    num_chunks: int


# --- Роуты ---


def _sse(event: str, data: dict) -> str:
    """Форматирует Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Загрузка и индексация PDF-документа с прогрессом через SSE."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Поддерживаются только PDF-файлы")

    doc_id = str(uuid.uuid4())[:8]
    file_path = UPLOAD_DIR / f"{doc_id}.pdf"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info("Загружен файл %s → %s", file.filename, doc_id)
    filename = file.filename

    async def event_stream():
        try:
            # 1. Парсинг PDF
            yield _sse("progress", {"step": 1, "total": 4, "message": "Парсинг PDF..."})
            parsed = await asyncio.to_thread(parse_pdf, str(file_path))
            logger.info("Распарсен: %d стр., %d символов", parsed.num_pages, len(parsed.text))

            # 2. Разбиение на чанки
            yield _sse("progress", {"step": 2, "total": 4,
                                    "message": f"Разбиение текста ({parsed.num_pages} стр.)..."})
            chunks = await asyncio.to_thread(split_text, parsed.text)
            logger.info("Разбит на %d чанков", len(chunks))

            # 3. Генерация эмбеддингов
            yield _sse("progress", {"step": 3, "total": 4,
                                    "message": f"Генерация эмбеддингов ({len(chunks)} фрагм.)..."})
            embeddings = await asyncio.to_thread(embeddings_client.embed_texts, chunks)

            # 4. Сохранение в ChromaDB
            yield _sse("progress", {"step": 4, "total": 4,
                                    "message": "Сохранение в базу знаний..."})
            metadatas = [
                {"doc_id": doc_id, "chunk_index": i, "title": parsed.title}
                for i in range(len(chunks))
            ]
            await asyncio.to_thread(
                vector_store.add_documents,
                doc_id=doc_id,
                chunks=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            doc_info = {
                "doc_id": doc_id,
                "filename": filename,
                "title": parsed.title,
                "num_pages": parsed.num_pages,
                "num_chunks": len(chunks),
            }
            documents_registry[doc_id] = doc_info
            logger.info("Документ %s проиндексирован", doc_id)

            yield _sse("done", doc_info)
        except Exception as e:
            logger.exception("Upload indexing failed")
            yield _sse("error", {"detail": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Вопрос по загруженным документам (RAG)."""
    logger.info("Вопрос: %s", request.question)

    result = await asyncio.to_thread(
        run_qa,
        question=request.question,
        vector_store=vector_store,
        embeddings_client=embeddings_client,
        groq_api_key=settings.groq_api_key,
        model=settings.llm_model,
    )

    # Извлекаем источники из сообщений агента
    sources = []
    for msg in result.get("messages", []):
        if hasattr(msg, "content") and isinstance(msg.content, str):
            for match in re.finditer(
                r"\[Фрагмент (\d+)\].*?Документ: (.+?), чанк (\d+)", msg.content
            ):
                sources.append({
                    "fragment": int(match.group(1)),
                    "doc_id": match.group(2),
                    "chunk_index": int(match.group(3)),
                })

    return AskResponse(answer=result["answer"], sources=sources)


@app.post("/review", response_model=ReviewResponse)
async def review_text_endpoint(request: ReviewRequest):
    """Стилистическая проверка научного текста."""
    if not request.text.strip():
        raise HTTPException(400, "Текст не может быть пустым")

    logger.info("Рецензирование: %d символов", len(request.text))

    output = await asyncio.to_thread(
        run_review,
        text=request.text,
        groq_api_key=settings.groq_api_key,
        model=settings.llm_model,
    )

    # Пытаемся извлечь оценку из ответа
    score = None
    score_match = re.search(r"(\d+)\s*(?:/|из)\s*10", output)
    if not score_match:
        score_match = re.search(r"[Оо]ценка:\s*(\d+)", output)
    if score_match:
        score = float(score_match.group(1))

    return ReviewResponse(comments=output, score=score)


@app.post("/summarize", response_model=SummaryResponse)
async def summarize_document(doc_id: str):
    """Генерация аннотации для загруженного документа."""
    if doc_id not in documents_registry:
        raise HTTPException(404, f"Документ {doc_id} не найден")

    logger.info("Аннотирование документа %s", doc_id)

    text = vector_store.get_document_text(doc_id)
    if not text:
        raise HTTPException(404, "Текст документа не найден в хранилище")

    # Ограничиваем текст для LLM (первые ~15000 символов)
    truncated_text = text[:15000]

    def _summarize(text: str) -> str:
        chain = create_summary_chain(
            groq_api_key=settings.groq_api_key,
            model=settings.llm_model,
        )
        return chain.invoke({"text": text}).content

    output = await asyncio.to_thread(_summarize, truncated_text)

    # Парсим ключевые слова
    keywords = []
    kw_match = re.search(r"\*\*Ключевые слова:\*\*\s*(.+)", output)
    if kw_match:
        keywords = [kw.strip() for kw in kw_match.group(1).split(",")]

    # Парсим аннотацию
    abstract = output
    abs_match = re.search(
        r"\*\*Аннотация:\*\*\s*(.+?)(?:\*\*Ключевые слова|$)",
        output,
        re.DOTALL,
    )
    if abs_match:
        abstract = abs_match.group(1).strip()

    return SummaryResponse(abstract=abstract, keywords=keywords)


@app.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    """Список загруженных документов."""
    return [DocumentInfo(**doc) for doc in documents_registry.values()]


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Удаление документа из индекса."""
    if doc_id not in documents_registry:
        raise HTTPException(404, f"Документ {doc_id} не найден")

    vector_store.delete_document(doc_id)
    del documents_registry[doc_id]

    # Удаляем файл
    pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
    if pdf_path.exists():
        pdf_path.unlink()

    logger.info("Документ %s удалён", doc_id)
    return {"status": "deleted", "doc_id": doc_id}
