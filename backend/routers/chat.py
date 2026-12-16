"""会话与问答路由：普通问答 + SSE 流式问答。"""
import json
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.auth import get_current_user
from backend.config import settings
from backend.database import (
    add_message,
    create_conversation,
    get_conversation,
    get_message,
    list_conversations,
    list_messages,
    log_action,
    recent_messages,
    set_message_feedback,
    touch_conversation,
)
from backend.rag.pipeline import answer, stream_answer
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationOut,
    FeedbackRequest,
    MessageOut,
)

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _is_admin(user: dict) -> bool:
    return user.get("role") == "admin"


def _prepare(payload: ChatRequest, user: dict) -> tuple[int, str, list[dict]]:
    """校验问题与会话归属，写入用户消息，返回 (会话ID, 问题, 历史消息)。"""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    conversation_id = payload.conversation_id
    history: list[dict] = []
    if conversation_id is None:
        conversation_id = create_conversation(user["id"], question)
    else:
        conversation = get_conversation(conversation_id)
        if conversation is None or conversation["user_id"] != user["id"]:
            raise HTTPException(status_code=404, detail="会话不存在")
        history = recent_messages(conversation_id, settings.history_turns * 2)

    add_message(conversation_id, "user", question)
    return conversation_id, question, history


@router.get("/conversations", response_model=list[ConversationOut])
def get_conversations(user: dict = Depends(get_current_user)) -> list[ConversationOut]:
    return [ConversationOut(**item) for item in list_conversations(user["id"])]


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
def get_messages(
    conversation_id: int, user: dict = Depends(get_current_user)
) -> list[MessageOut]:
    conversation = get_conversation(conversation_id)
    if conversation is None or conversation["user_id"] != user["id"]:
        raise HTTPException(status_code=404, detail="会话不存在")
    return [MessageOut(**item) for item in list_messages(conversation_id)]


@router.post("/message", response_model=ChatResponse)
def send_message(
    payload: ChatRequest, user: dict = Depends(get_current_user)
) -> ChatResponse:
    conversation_id, question, history = _prepare(payload, user)

    started = time.perf_counter()
    try:
        result = answer(
            question,
            user_id=user["id"],
            is_admin=_is_admin(user),
            history=history,
            group_ids=payload.group_ids,
        )
    except Exception as exc:
        log_action(
            user["id"],
            "answer",
            question[:100],
            int((time.perf_counter() - started) * 1000),
            False,
            str(exc)[:500],
        )
        raise HTTPException(status_code=500, detail=f"问答失败：{exc}")

    message_id = add_message(
        conversation_id, "assistant", result["answer"], result["sources"]
    )
    touch_conversation(conversation_id)

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        conversation_id=conversation_id,
        message_id=message_id,
    )


@router.post("/stream")
def stream_message(
    payload: ChatRequest, user: dict = Depends(get_current_user)
) -> StreamingResponse:
    """SSE 流式问答：sources → delta* → done。"""
    conversation_id, question, history = _prepare(payload, user)
    is_admin = _is_admin(user)

    def event_stream():
        sources: list[dict] = []
        try:
            for event in stream_answer(
                question, user["id"], is_admin, history, payload.group_ids
            ):
                if event["type"] == "sources":
                    sources = event["sources"]
                elif event["type"] == "done":
                    text = event.get("answer", "")
                    message_id = add_message(
                        conversation_id, "assistant", text, sources
                    )
                    touch_conversation(conversation_id)
                    event = {
                        "type": "done",
                        "conversation_id": conversation_id,
                        "message_id": message_id,
                    }
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        except Exception as exc:  # 输出已开始，用事件告知前端
            yield "data: " + json.dumps(
                {"type": "error", "message": f"问答失败：{exc}"}, ensure_ascii=False
            ) + "\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/messages/{message_id}/feedback")
def submit_feedback(
    message_id: int,
    payload: FeedbackRequest,
    user: dict = Depends(get_current_user),
) -> dict:
    """对一条助手消息提交反馈：1=👍，-1=👎，0=取消。仅本人或管理员。"""
    if payload.feedback not in (-1, 0, 1):
        raise HTTPException(status_code=400, detail="feedback 取值须为 -1 / 0 / 1")
    msg = get_message(message_id)
    if msg is None:
        raise HTTPException(status_code=404, detail="消息不存在")
    if msg.get("role") != "assistant":
        raise HTTPException(status_code=400, detail="只能对助手回答提交反馈")
    if not (_is_admin(user) or msg.get("owner_id") == user["id"]):
        raise HTTPException(status_code=403, detail="无权反馈该消息")
    set_message_feedback(message_id, payload.feedback)
    log_action(
        user["id"], "feedback", str(message_id), 0, True, f"feedback={payload.feedback}"
    )
    return {"status": "ok", "message_id": message_id, "feedback": payload.feedback}
