"""Embedding 客户端（OpenAI 兼容接口），全局缓存。"""
from functools import lru_cache

from openai import OpenAI

from backend.config import settings

BATCH_SIZE = 32


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return OpenAI(
        base_url=settings.embed_base_url,
        api_key=settings.embed_api_key,
        timeout=60,
        max_retries=2,
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    client = get_client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        resp = client.embeddings.create(model=settings.embed_model, input=batch)
        vectors.extend([item.embedding for item in resp.data])
    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
