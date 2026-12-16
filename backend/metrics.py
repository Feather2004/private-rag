"""Prometheus 指标定义与记录助手。"""
from prometheus_client import Counter, Histogram

QUESTIONS = Counter("rag_questions_total", "问答请求数", ["mode"])
NO_HIT = Counter("rag_no_hit_total", "无召回次数")
ERRORS = Counter("rag_errors_total", "问答失败次数")
UPLOADS = Counter("rag_uploads_total", "文档上传次数", ["result"])
INDEXED_CHUNKS = Counter("rag_indexed_chunks_total", "入库片段总数")
ANSWER_SECONDS = Histogram(
    "rag_answer_seconds",
    "问答总耗时（秒）",
    buckets=(0.2, 0.5, 1, 2, 3, 5, 8, 13, 21, 34),
)
TTFT_SECONDS = Histogram(
    "rag_ttft_seconds",
    "流式首字耗时（秒）",
    buckets=(0.1, 0.2, 0.5, 1, 2, 3, 5, 8),
)
RETRIEVAL_HITS = Histogram(
    "rag_retrieval_hits",
    "单次检索召回片段数",
    buckets=(0, 1, 2, 3, 4, 6, 8, 12),
)


def record_question(
    mode: str,
    hits: int,
    total_ms: int,
    ttft_ms: int = 0,
    failed: bool = False,
) -> None:
    """记录一次问答的关键指标。"""
    QUESTIONS.labels(mode=mode).inc()
    RETRIEVAL_HITS.observe(hits)
    ANSWER_SECONDS.observe(max(total_ms, 0) / 1000)
    if ttft_ms > 0:
        TTFT_SECONDS.observe(ttft_ms / 1000)
    if hits == 0:
        NO_HIT.inc()
    if failed:
        ERRORS.inc()
