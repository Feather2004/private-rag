"""全局配置：从 .env 读取 Qdrant / LLM / Embedding / 切片检索 / 认证 / 路径。"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "private_rag"
    vector_size: int = 1024

    # LLM（DeepSeek，OpenAI 兼容）
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2

    # Embedding（硅基流动等 OpenAI 兼容服务）
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""
    embed_model: str = "BAAI/bge-large-zh-v1.5"

    # 切片 / 检索
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 4
    history_turns: int = 3
    max_upload_mb: int = 50

    # 重排
    use_rerank: bool = False
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # 查询改写 + 多路召回
    use_query_rewrite: bool = True

    # 认证
    jwt_secret: str = "please-change-this-secret"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 1440

    # 初始管理员
    admin_user: str = "admin"
    admin_pass: str = "admin123"

    # 路径
    upload_dir: str = str(DATA_DIR / "uploads")
    sqlite_path: str = str(DATA_DIR / "sqlite" / "rag.db")
    log_dir: str = str(DATA_DIR / "logs")


settings = Settings()


def ensure_dirs() -> None:
    """确保数据目录存在。"""
    for path in (settings.upload_dir, settings.log_dir, str(Path(settings.sqlite_path).parent)):
        Path(path).mkdir(parents=True, exist_ok=True)
