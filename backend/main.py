"""FastAPI 入口。"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.auth import get_current_user
from backend.config import ensure_dirs
from backend.database import init_db, metrics_quality, metrics_summary
from backend.rag.vectorstore import ensure_collection
from backend.routers import auth, chat, documents, groups


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    init_db()
    try:
        ensure_collection()
    except Exception as exc:
        print(f"[warn] Qdrant 暂不可用，请确认 Docker 已启动：{exc}")
    yield


app = FastAPI(title="企业私有文档 RAG 平台", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(groups.router)


@app.get("/api/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/metrics/summary", tags=["system"])
def metrics(days: int = 7, user: dict = Depends(get_current_user)) -> dict:
    """问答指标汇总：普通用户看自己，管理员看全部。"""
    return metrics_summary(
        user_id=user["id"],
        is_admin=user.get("role") == "admin",
        days=min(max(days, 1), 90),
    )


@app.get("/api/metrics/quality", tags=["system"])
def quality_metrics(days: int = 7, user: dict = Depends(get_current_user)) -> dict:
    """质量看板统计（仅管理员）：未命中 Top / 反馈分布 / 引用 Top / 平均命中数。"""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可查看质量看板")
    return metrics_quality(days=min(max(days, 1), 90))


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus 抓取端点。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
