"""Application configuration via environment variables."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Model Gateway
    model_provider: str = "qwen"
    model_name: str = "qwen-plus"
    model_api_key: str = ""
    model_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model_fallback_base_url: str = "https://openrouter.ai/api/v1"
    model_fallback_api_key: str = ""
    model_fallback_name: str = "qwen/qwen3-235b-a22b"

    # Embedding
    embedding_model: str = "text-embedding-v3"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # Vision/OCR fallback for screenshots and scanned PDFs
    vision_model: str = "qwen3-vl-flash"
    vision_fallback_models: str = "qwen-vl-plus,qwen-vl-ocr"
    vision_api_key: str = ""
    vision_base_url: str = ""
    vision_max_pages: int = 30

    # Database
    database_url: str = "sqlite+aiosqlite:///./thesislens.db"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Storage
    storage_backend: str = "local"
    storage_path: str = "./data/uploads"

    # Auth
    jwt_secret_key: str = "dev-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440

    # Agent
    agent_max_steps: int = 30
    agent_token_budget: int = 200000
    agent_tool_timeout: int = 60
    agent_model_timeout: int = 120

    # Server
    host: str = "0.0.0.0"
    port: int = 9000
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    ssl_verify: bool = True

    # Tavily
    tavily_api_key: str = ""

    class Config:
        env_file = (".env", "../.env")
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
