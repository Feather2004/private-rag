"""知识库分组路由：列表 / 创建 / 重命名 / 删除 / payload 同步。"""
from fastapi import APIRouter, Depends, HTTPException

from backend.auth import get_current_user
from backend.database import (
    count_group_docs,
    create_group,
    delete_group,
    get_group,
    list_documents,
    list_groups,
    log_action,
    rename_group,
)
from backend.rag.vectorstore import set_payload_by_source
from backend.schemas import GroupCreate, GroupOut, GroupUpdate

router = APIRouter(prefix="/api/groups", tags=["groups"])


def _is_admin(user: dict) -> bool:
    return user.get("role") == "admin"


@router.get("", response_model=list[GroupOut])
def get_groups(user: dict = Depends(get_current_user)) -> list[GroupOut]:
    return [GroupOut(**g) for g in list_groups(user["id"], _is_admin(user))]


@router.post("", response_model=GroupOut)
def create_group_endpoint(
    payload: GroupCreate, user: dict = Depends(get_current_user)
) -> GroupOut:
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="仅管理员可创建分组")
    gid = create_group(payload.name, user["id"])
    log_action(user["id"], "group_create", payload.name, 0, True, f"group_id={gid}")
    return GroupOut(**get_group(gid))


@router.put("/{group_id}", response_model=GroupOut)
def update_group(
    group_id: int, payload: GroupUpdate, user: dict = Depends(get_current_user)
) -> GroupOut:
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="分组不存在")
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="仅管理员可管理分组")
    if group.get("name") == "未分组":
        raise HTTPException(status_code=400, detail="默认分组「未分组」不可重命名")
    rename_group(group_id, payload.name)
    return GroupOut(**get_group(group_id))


@router.delete("/{group_id}")
def remove_group(group_id: int, user: dict = Depends(get_current_user)) -> dict:
    group = get_group(group_id)
    if group is None:
        raise HTTPException(status_code=404, detail="分组不存在")
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="仅管理员可管理分组")
    if group.get("name") == "未分组":
        raise HTTPException(status_code=400, detail="默认分组「未分组」不可删除")
    if count_group_docs(group_id) > 0:
        raise HTTPException(status_code=400, detail="分组内仍有文档，请先移空再删除")
    delete_group(group_id)
    log_action(user["id"], "group_delete", group.get("name"), 0, True)
    return {"status": "deleted", "id": group_id}


@router.post("/sync-payload")
def sync_group_payload(user: dict = Depends(get_current_user)) -> dict:
    """把 documents.group_id 同步写入 Qdrant 向量 payload（仅管理员，初始化用）。"""
    if not _is_admin(user):
        raise HTTPException(status_code=403, detail="仅管理员可操作")
    docs = list_documents(0, True)
    done = 0
    for doc in docs:
        gid = doc.get("group_id")
        if gid is not None:
            set_payload_by_source(doc["filename"], {"group_id": int(gid)})
            done += 1
    return {"status": "ok", "synced": done}
