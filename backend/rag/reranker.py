"""开关式重排：USE_RERANK=false 时直接截断，true 时调用硅基流动 Rerank API。"""
import httpx

from backend.config import settings

_client = None


def _get_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=30)
    return _client


def rerank(question: str, chunks: list[dict], top_n: int) -> list[dict]:
    if not chunks:
        return []
    if not settings.use_rerank:
        return chunks[:top_n]

    try:
        resp = _get_client().post(
            f"{settings.embed_base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {settings.embed_api_key}"},
            json={
                "model": settings.rerank_model,
                "query": question,
                "documents": [c["content"] for c in chunks],
                "top_n": top_n,
                "return_documents": False,
            },
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return chunks[:top_n]
        ranked = sorted(results, key=lambda r: r["relevance_score"], reverse=True)
        return [
            {**chunks[r["index"]], "score": float(r["relevance_score"])}
            for r in ranked[:top_n]
        ]
    except Exception as exc:  # 重排不可用时降级为向量分数
        print(f"[warn] 重排失败，降级为向量分数：{exc}")
        return chunks[:top_n]
