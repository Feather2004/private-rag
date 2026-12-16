"""RAG 主链路：入库索引 + 检索问答（普通 / 流式）。"""
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

from openai import OpenAI

from backend import metrics as prom
from backend.config import settings
from backend.database import (
    get_document,
    log_action,
    record_metric,
    update_document,
)
from backend.rag.embedding import embed_query, embed_texts
from backend.rag.loader import load_and_split
from backend.rag.reranker import rerank
from backend.rag.vectorstore import delete_by_source, search, upsert

NO_ANSWER = "知识库暂无相关内容"

SYSTEM_PROMPT = (
    "你是企业私有知识库的问答助手。请严格只依据下方提供的【参考资料】回答用户问题。"
    "如果参考资料中没有相关信息，必须直接回答“知识库暂无相关内容”，"
    "不要编造、不要引用资料之外的知识。回答使用中文，条理清晰，必要时分点说明。"
)


@lru_cache(maxsize=1)
def get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=120,
        max_retries=2,
    )


def file_sha256(path: str) -> str:
    """计算文件内容哈希，用于增量索引判断。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_document(document_id: int, filename: str, file_path: str) -> None:
    """解析 → 切片 → 删除同名旧向量 → 写入 Qdrant → 回写文档状态。"""
    started = time.perf_counter()
    try:
        update_document(document_id, status="processing", error="")
        doc = get_document(document_id) or {}
        if not Path(file_path).exists():
            candidate = Path(settings.upload_dir) / (
                doc.get("stored_name") or Path(file_path).name
            )
            if candidate.exists():
                file_path = str(candidate)
        digest = file_sha256(file_path)
        chunks = load_and_split(file_path, filename)
        vectors = embed_texts([c["content"] for c in chunks])
        meta = {
            "doc_id": document_id,
            "owner_id": doc.get("owner_id"),
            "is_public": bool(doc.get("is_public")),
            "group_id": doc.get("group_id"),
        }
        delete_by_source(filename)
        upsert(chunks, vectors, meta)
        prom.INDEXED_CHUNKS.inc(len(chunks))
        update_document(
            document_id,
            status="ready",
            chunk_count=len(chunks),
            file_hash=digest,
        )
        log_action(
            None,
            "index",
            filename,
            int((time.perf_counter() - started) * 1000),
            True,
            f"chunks={len(chunks)}",
        )
    except Exception as exc:
        message = str(exc)[:500]
        update_document(document_id, status="failed", error=message)
        log_action(
            None,
            "index",
            filename,
            int((time.perf_counter() - started) * 1000),
            False,
            message,
        )
        print(f"[error] 文档入库失败 {filename}: {exc}")


def _history_query(question: str, history: Optional[list[dict]]) -> str:
    """把上一轮问题带入检索，支持“那住宿呢”这类指代。"""
    if not history:
        return question
    last_user = next(
        (m["content"] for m in reversed(history) if m.get("role") == "user"), ""
    )
    if not last_user or last_user == question:
        return question
    return f"{last_user}\n{question}"[:1000]


def _history_messages(history: Optional[list[dict]], turns: int) -> list[dict]:
    if not history:
        return []
    items = [
        {"role": m["role"], "content": m["content"][:800]}
        for m in history
        if m.get("role") in ("user", "assistant")
    ]
    return items[-(turns * 2):]


REWRITE_PROMPT = (
    "你是查询改写助手。给定用户当前问题（可能含多轮上下文），"
    "输出 1~3 个语义等价或互补的检索查询用于向量召回。"
    "只输出 JSON 字符串数组，不要解释，不要代码块。例如：[\"查询1\",\"查询2\"]"
)


def _rewrite_query(question: str, history: Optional[list[dict]]) -> list[str]:
    """调用 LLM（temperature=0，10s 超时）生成改写查询；失败抛异常由调用方降级。"""
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": _history_query(question, history)},
    ]
    resp = get_llm_client().chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0,
        timeout=10,
    )
    text = (resp.choices[0].message.content or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("改写结果不是数组")
    queries = [str(q).strip() for q in data if str(q).strip()]
    if not queries:
        raise ValueError("改写结果为空")
    if question not in queries:
        queries.insert(0, question)
    return queries[:3]


def _retrieve(
    question: str,
    user_id: Optional[int],
    is_admin: bool,
    history: Optional[list[dict]] = None,
    group_ids: Optional[list[int]] = None,
) -> list[dict]:
    if settings.use_query_rewrite:
        try:
            queries = _rewrite_query(question, history) or [question]
        except Exception as exc:
            print(f"[warn] 查询改写失败，回退原问题：{exc}")
            queries = [question]
    else:
        queries = [question]

    limit = settings.top_k * 2 if settings.use_rerank else settings.top_k
    merged: dict[tuple, dict] = {}
    for idx, q in enumerate(queries):
        target = _history_query(q, history) if idx == 0 else q
        hits = search(
            embed_query(target),
            limit,
            user_id=user_id,
            is_admin=is_admin,
            group_ids=group_ids,
        )
        for h in hits:
            ci = h.get("chunk_index")
            key = (h["source"], ci) if ci is not None else (h["source"], h["content"])
            if key not in merged or h["score"] > merged[key]["score"]:
                merged[key] = h
    return rerank(question, list(merged.values()), settings.top_k)


def _to_sources(hits: list[dict]) -> list[dict]:
    return [
        {
            "source": hit["source"],
            "content": hit["content"],
            "page": hit.get("page"),
            "chunk_index": hit.get("chunk_index"),
            "score": round(float(hit["score"]), 4),
        }
        for hit in hits
    ]


def _build_messages(
    question: str,
    hits: list[dict],
    history: Optional[list[dict]] = None,
) -> list[dict]:
    context = "\n\n".join(
        f"[资料{i}] 来源：{hit['source']}\n{hit['content']}"
        for i, hit in enumerate(hits, 1)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_history_messages(history, settings.history_turns))
    messages.append(
        {
            "role": "user",
            "content": f"【参考资料】\n{context}\n\n【用户问题】\n{question}",
        }
    )
    return messages


def answer(
    question: str,
    user_id: Optional[int] = None,
    is_admin: bool = True,
    history: Optional[list[dict]] = None,
    group_ids: Optional[list[int]] = None,
) -> dict[str, Any]:
    """提问 → 向量化 → 召回（可选重排）→ 拼 prompt → DeepSeek 生成答案。"""
    started = time.perf_counter()
    try:
        hits = _retrieve(question, user_id, is_admin, history, group_ids)
        duration = int((time.perf_counter() - started) * 1000)

        if not hits:
            log_action(
                user_id,
                "chat",
                question[:100],
                duration,
                True,
                "no-hit",
            )
            record_metric(user_id, question, 0, duration, duration)
            prom.record_question("sync", 0, duration)
            return {"answer": NO_ANSWER, "sources": []}

        resp = get_llm_client().chat.completions.create(
            model=settings.llm_model,
            messages=_build_messages(question, hits, history),
            temperature=settings.llm_temperature,
        )
        answer_text = (resp.choices[0].message.content or "").strip()

        total = int((time.perf_counter() - started) * 1000)
        log_action(
            user_id,
            "chat",
            question[:100],
            total,
            True,
            f"hits={len(hits)}",
        )
        record_metric(user_id, question, len(hits), 0, total)
        prom.record_question("sync", len(hits), total)
        return {"answer": answer_text, "sources": _to_sources(hits)}
    except Exception as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        log_action(
            user_id,
            "chat",
            question[:100],
            elapsed,
            False,
            str(exc)[:500],
        )
        prom.record_question("sync", 0, elapsed, failed=True)
        raise


def stream_answer(
    question: str,
    user_id: Optional[int] = None,
    is_admin: bool = True,
    history: Optional[list[dict]] = None,
    group_ids: Optional[list[int]] = None,
) -> Iterator[dict[str, Any]]:
    """流式问答：先返回来源，再逐段输出文本，最后返回 done。"""
    started = time.perf_counter()
    try:
        hits = _retrieve(question, user_id, is_admin, history, group_ids)
        yield {"type": "sources", "sources": _to_sources(hits)}

        if not hits:
            duration = int((time.perf_counter() - started) * 1000)
            log_action(
                user_id,
                "chat",
                question[:100],
                duration,
                True,
                "no-hit",
            )
            record_metric(user_id, question, 0, duration, duration)
            prom.record_question("stream", 0, duration)
            yield {"type": "delta", "text": NO_ANSWER}
            yield {"type": "done", "answer": NO_ANSWER}
            return

        stream = get_llm_client().chat.completions.create(
            model=settings.llm_model,
            messages=_build_messages(question, hits, history),
            temperature=settings.llm_temperature,
            stream=True,
        )
        parts: list[str] = []
        first_delta_at: Optional[float] = None
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                if first_delta_at is None:
                    first_delta_at = time.perf_counter()
                parts.append(delta)
                yield {"type": "delta", "text": delta}

        text = "".join(parts).strip()
        total = int((time.perf_counter() - started) * 1000)
        ttft = (
            int((first_delta_at - started) * 1000) if first_delta_at else total
        )
        log_action(
            user_id,
            "chat",
            question[:100],
            total,
            True,
            f"hits={len(hits)} stream",
        )
        record_metric(user_id, question, len(hits), ttft, total)
        prom.record_question("stream", len(hits), total, ttft)
        yield {"type": "done", "answer": text}
    except Exception as exc:
        elapsed = int((time.perf_counter() - started) * 1000)
        log_action(
            user_id,
            "chat",
            question[:100],
            elapsed,
            False,
            str(exc)[:500],
        )
        prom.record_question("stream", 0, elapsed, failed=True)
        yield {"type": "error", "message": f"问答失败：{exc}"}
