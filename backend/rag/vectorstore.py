"""Qdrant 向量库：集合管理、写入、按来源删除、Top-K 检索。"""
import uuid
from functools import lru_cache
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.config import settings

UPSERT_BATCH = 128


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, timeout=30)


def ensure_collection() -> None:
    client = get_client()
    try:
        client.get_collection(settings.qdrant_collection)
    except Exception:
        try:
            client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=settings.vector_size, distance=Distance.COSINE
                ),
            )
        except Exception:
            # 并发创建时可能已被别的请求建好，忽略
            client.get_collection(settings.qdrant_collection)


def upsert(
    chunks: list[dict[str, str]], vectors: list[list[float]], meta: dict
) -> None:
    ensure_collection()
    client = get_client()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "content": chunk["content"],
                "source": chunk["source"],
                "page": chunk.get("page", 1),
                "chunk_index": chunk.get("chunk_index", 0),
                **meta,
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=points[start : start + UPSERT_BATCH],
        )


def set_payload_by_source(source: str, payload: dict) -> None:
    """更新某文件全部向量的 payload（如可见性变更）。"""
    ensure_collection()
    get_client().set_payload(
        collection_name=settings.qdrant_collection,
        payload=payload,
        points=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source))]
            )
        ),
    )


def delete_by_source(source: str) -> None:
    ensure_collection()
    get_client().delete(
        collection_name=settings.qdrant_collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source))]
            )
        ),
    )


def search(
    query_vector: list[float],
    top_k: int,
    user_id: Optional[int] = None,
    is_admin: bool = True,
    group_ids: Optional[list[int]] = None,
) -> list[dict]:
    """检索 Top-K；非管理员按 owner_id / is_public 过滤，可叠加 group_ids 过滤。"""
    ensure_collection()

    must_conds: list = []
    if group_ids:
        must_conds.append(
            FieldCondition(key="group_id", match=MatchAny(any=group_ids))
        )

    should_conds: Optional[list] = None
    if not is_admin:
        if user_id is None:
            return []
        should_conds = [
            FieldCondition(key="owner_id", match=MatchValue(value=user_id)),
            FieldCondition(key="is_public", match=MatchValue(value=True)),
        ]

    query_filter: Optional[Filter] = None
    if must_conds and should_conds:
        query_filter = Filter(must=must_conds, should=should_conds)
    elif must_conds:
        query_filter = Filter(must=must_conds)
    elif should_conds:
        query_filter = Filter(should=should_conds)

    client = get_client()
    try:
        result = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        points = result.points
    except AttributeError:  # 兼容旧版 qdrant-client
        points = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )

    hits = []
    for p in points:
        payload = p.payload or {}
        hits.append(
            {
                "content": payload.get("content", ""),
                "source": payload.get("source", "unknown"),
                "page": payload.get("page"),
                "chunk_index": payload.get("chunk_index"),
                "score": float(p.score),
            }
        )
    return hits
