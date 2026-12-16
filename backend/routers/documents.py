"""文档路由：上传（增量）、列表（按权限）、删除、重建索引。"""
import hashlib
import time
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)

from backend import metrics as prom
from backend.auth import get_current_user
from backend.config import settings
from backend.database import (
    create_document,
    delete_document,
    get_document,
    get_document_by_filename,
    get_group,
    list_documents,
    log_action,
    resolve_document_path,
    set_document_group,
    set_document_visibility,
    update_document,
    update_document_source,
)
from backend.rag.loader import SUPPORTED_SUFFIXES
from backend.rag.pipeline import file_sha256, index_document
from backend.rag.vectorstore import delete_by_source, set_payload_by_source
from backend.schemas import DocumentOut, GroupAssign

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _is_admin(user: dict) -> bool:
    return user.get("role") == "admin"


def _check_access(doc: dict, user: dict, write: bool = False) -> None:
    """管理员全权；作者可读写；公开文档仅可读。"""
    if _is_admin(user) or doc.get("owner_id") == user["id"]:
        return
    if not write and doc.get("is_public"):
        return
    raise HTTPException(status_code=403, detail="无权访问该文档")


@router.post("/upload", response_model=DocumentOut)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    is_public: bool = Form(False),
    user: dict = Depends(get_current_user),
) -> DocumentOut:
    started = time.perf_counter()
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"仅支持 {', '.join(sorted(SUPPORTED_SUFFIXES))} 格式",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的文件为空")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"文件超过 {settings.max_upload_mb}MB 限制",
        )

    digest = hashlib.sha256(content).hexdigest()

    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    dest = Path(settings.upload_dir) / stored_name
    dest.write_bytes(content)

    existing = get_document_by_filename(filename)
    if existing is not None:
        _check_access(existing, user, write=True)
        unchanged = existing["status"] == "ready" and existing["file_hash"] == digest
        old_path = existing["path"]
        update_document_source(existing["id"], stored_name, str(dest), len(content), digest)
        set_document_visibility(existing["id"], is_public)
        set_payload_by_source(filename, {"is_public": is_public})
        if old_path and old_path != str(dest):
            Path(old_path).unlink(missing_ok=True)

        if unchanged:
            duration = int((time.perf_counter() - started) * 1000)
            log_action(
                user["id"], "upload", filename, duration, True, "unchanged-skip-index"
            )
            prom.UPLOADS.labels(result="skip").inc()
            return DocumentOut(**get_document(existing["id"]))

        update_document(existing["id"], status="pending", error="")
        background_tasks.add_task(
            index_document, existing["id"], filename, str(dest)
        )
        log_action(
            user["id"],
            "upload",
            filename,
            int((time.perf_counter() - started) * 1000),
            True,
            f"doc_id={existing['id']} reindex",
        )
        prom.UPLOADS.labels(result="reindex").inc()
        return DocumentOut(**get_document(existing["id"]))

    doc_id = create_document(
        filename,
        stored_name,
        str(dest),
        len(content),
        owner_id=user["id"],
        is_public=is_public,
        file_hash=digest,
    )
    background_tasks.add_task(index_document, doc_id, filename, str(dest))
    log_action(
        user["id"],
        "upload",
        filename,
        int((time.perf_counter() - started) * 1000),
        True,
        f"doc_id={doc_id}",
    )
    prom.UPLOADS.labels(result="pending").inc()
    return DocumentOut(**get_document(doc_id))


@router.get("/", response_model=list[DocumentOut])
def get_documents(user: dict = Depends(get_current_user)) -> list[DocumentOut]:
    docs = list_documents(user["id"], _is_admin(user))
    return [DocumentOut(**doc) for doc in docs]


@router.delete("/{doc_id}")
def remove_document(doc_id: int, user: dict = Depends(get_current_user)) -> dict:
    doc = get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    _check_access(doc, user, write=True)

    started = time.perf_counter()
    try:
        delete_by_source(doc["filename"])
        Path(doc["path"]).unlink(missing_ok=True)
        delete_document(doc_id)
    except Exception as exc:
        log_action(
            user["id"],
            "delete",
            doc["filename"],
            int((time.perf_counter() - started) * 1000),
            False,
            str(exc)[:500],
        )
        raise HTTPException(status_code=500, detail=f"删除失败：{exc}")

    log_action(
        user["id"],
        "delete",
        doc["filename"],
        int((time.perf_counter() - started) * 1000),
        True,
    )
    return {"status": "deleted", "id": doc_id}


@router.post("/{doc_id}/reindex", response_model=DocumentOut)
def reindex_document(
    doc_id: int,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
) -> DocumentOut:
    doc = get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    _check_access(doc, user, write=True)

    file_path = resolve_document_path(doc)
    if not Path(file_path).exists():
        update_document(doc_id, status="failed", error="原始文件丢失，请重新上传")
        raise HTTPException(status_code=400, detail="原始文件丢失，请重新上传")

    if doc["status"] == "ready" and doc["file_hash"] == file_sha256(file_path):
        log_action(user["id"], "reindex", doc["filename"], 0, True, "skipped-unchanged")
        return DocumentOut(**doc)

    update_document(doc_id, status="pending", error="")
    background_tasks.add_task(index_document, doc_id, doc["filename"], file_path)
    log_action(user["id"], "reindex", doc["filename"], 0, True)
    return DocumentOut(**get_document(doc_id))


@router.post("/{doc_id}/group", response_model=DocumentOut)
def assign_document_group(
    doc_id: int,
    payload: GroupAssign,
    user: dict = Depends(get_current_user),
) -> DocumentOut:
    doc = get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    _check_access(doc, user, write=True)
    if get_group(payload.group_id) is None:
        raise HTTPException(status_code=404, detail="分组不存在")
    set_document_group(doc_id, payload.group_id)
    set_payload_by_source(doc["filename"], {"group_id": payload.group_id})
    log_action(
        user["id"], "group_assign", doc["filename"], 0, True,
        f"group_id={payload.group_id}",
    )
    return DocumentOut(**get_document(doc_id))
