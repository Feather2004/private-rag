"""认证路由：登录、管理员创建用户。"""
import time

from fastapi import APIRouter, Depends, HTTPException, status

from backend.auth import authenticate_user, create_access_token, get_current_user
from backend.database import create_user, log_action
from backend.schemas import LoginRequest, TokenResponse, UserCreate, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest) -> TokenResponse:
    started = time.perf_counter()
    user = authenticate_user(payload.username, payload.password)
    duration = int((time.perf_counter() - started) * 1000)
    if user is None:
        log_action(None, "login", payload.username, duration, False, "用户名或密码错误")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误"
        )

    token = create_access_token(
        {"sub": str(user["id"]), "username": user["username"]}
    )
    log_action(user["id"], "login", payload.username, duration, True)
    return TokenResponse(
        access_token=token,
        username=user["username"],
        role=user.get("role", "user"),
    )


@router.post("/users", response_model=UserOut)
def create_new_user(
    payload: UserCreate, user: dict = Depends(get_current_user)
) -> UserOut:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可创建用户")
    role = payload.role if payload.role in ("user", "admin") else "user"
    try:
        user_id = create_user(payload.username, payload.password, role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    log_action(user["id"], "create_user", payload.username, 0, True, f"role={role}")
    return UserOut(id=user_id, username=payload.username, role=role)
