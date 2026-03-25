from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    embedding_model: str = "intfloat/multilingual-e5-small"
    llm_model: str = "llama-3.3-70b-versatile"
    chroma_persist_dir: str = "./data/chroma_db"
    upload_dir: str = "./data/uploads"

    telegram_bot_token: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
