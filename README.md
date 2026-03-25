# AI-агент для автоматизации работы с документами. RAG + LangGraph + Groq

AI-ассистент на базе RAG (Retrieval-Augmented Generation) для работы
с научными статьями. Загружайте PDF — задавайте вопросы, получайте
рецензии и автоматические аннотации.

## Возможности

- **Q&A по статьям** — задайте вопрос, получите ответ с цитатами из текста
- **Рецензирование** — автоматическая проверка научного стиля, логики, терминологии
- **Аннотации** — генерация structured abstract по стандартам научных журналов
- **Мультидокумент** — работа с несколькими статьями одновременно

## Стек

Python 3.12 · FastAPI · LangChain · LangGraph · Groq (Llama 3.3 70B) · ChromaDB · HuggingFace Embeddings · PyMuPDF

## Архитектура

```
┌─────────────────────────────────────────────────────┐
│                   FastAPI Server                     │
│                                                      │
│  POST /upload     — загрузка PDF, парсинг, индексация│
│  POST /ask        — вопрос по загруженным документам │
│  POST /review     — стилистическая проверка текста   │
│  POST /summarize  — генерация аннотации              │
│  GET  /documents  — список загруженных документов    │
│  DELETE /documents/{id} — удаление документа         │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │
│  │  PDF Parser   │  │  RAG Engine  │  │  LLM Layer │ │
│  │  (PyMuPDF)    │  │  (LangGraph) │  │  (Groq)    │ │
│  └──────┬───────┘  └──────┬───────┘  └─────┬──────┘ │
│         │                 │                 │        │
│         ▼                 ▼                 ▼        │
│  ┌──────────────────────────────────────────────────┐│
│  │              ChromaDB (векторное хранилище)       ││
│  └──────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────┘
```

## Быстрый старт

### Через Docker (рекомендуется)

```bash
git clone https://github.com/artmatv/sci-agent.git && cd sci-agent
cp .env.example .env
# Заполнить .env: GROQ_API_KEY (бесплатный на console.groq.com)
docker compose up --build
```

### Локально

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env
# Заполнить .env
uvicorn app.main:app --reload --port 8000
```

Открыть **http://localhost:8000/docs** для Swagger UI.

<img width="895" height="887" alt="image" src="https://github.com/user-attachments/assets/ebe068f2-5347-4620-ad98-5e02cf1558dc" />


## API

| Метод  | Эндпоинт            | Описание                         |
|--------|----------------------|----------------------------------|
| POST   | `/upload`            | Загрузка и индексация PDF        |
| POST   | `/ask`               | Вопрос по документам (RAG)       |
| POST   | `/review`            | Стилистическая проверка текста   |
| POST   | `/summarize?doc_id=` | Генерация аннотации              |
| GET    | `/documents`         | Список загруженных документов    |
| DELETE | `/documents/{id}`    | Удаление документа               |

## Примеры запросов

### Загрузка PDF

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@article.pdf"
```

### Вопрос по статье

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Какие методы использованы в исследовании?"}'
```

### Рецензирование текста

```bash
curl -X POST http://localhost:8000/review \
  -H "Content-Type: application/json" \
  -d '{"text": "Текст для проверки..."}'
```

## Тестирование

```bash
pytest tests/ -v
```

## Компоненты

| Компонент        | Технология                          | Назначение                              |
|------------------|-------------------------------------|-----------------------------------------|
| Web framework    | FastAPI + uvicorn                   | Async API, Swagger автодокументация     |
| LLM              | Groq (Llama 3.3 70B)               | Бесплатный, быстрый inference          |
| Orchestration    | LangChain + LangGraph               | Агенты, tool-use, промпты              |
| Vector DB        | ChromaDB                            | Локальное векторное хранилище          |
| Embeddings       | multilingual-e5-small (HuggingFace) | Локальные, бесплатные, русский язык   |
| PDF parsing      | PyMuPDF (fitz)                      | Извлечение текста из PDF               |
