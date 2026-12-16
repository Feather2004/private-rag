"""Pydantic 数据模型。"""
from typing import Optional

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str = "user"


class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=30)
    password: str = Field(min_length=6, max_length=72)
    role: str = "user"


class UserOut(BaseModel):
    id: int
    username: str
    role: str


class DocumentOut(BaseModel):
    id: int
    filename: str
    size: int
    status: str
    chunk_count: int
    error: Optional[str] = None
    owner_id: Optional[int] = None
    is_public: bool = False
    group_id: Optional[int] = None
    created_at: str
    updated_at: str


class ConversationOut(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str


class SourceChunk(BaseModel):
    source: str
    content: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    score: float


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    sources: list[SourceChunk] = Field(default_factory=list)
    feedback: Optional[int] = None
    created_at: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: Optional[int] = None
    group_ids: Optional[list[int]] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)
    conversation_id: int
    message_id: int


class FeedbackRequest(BaseModel):
    feedback: int  # 1 = 👍, -1 = 👎, 0 = 取消


class GroupCreate(BaseModel):
    name: str = Field(min_length=1, max_length=50)


class GroupUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=50)


class GroupAssign(BaseModel):
    group_id: int


class GroupOut(BaseModel):
    id: int
    name: str
    owner_id: Optional[int] = None
    doc_count: int = 0
    created_at: str
