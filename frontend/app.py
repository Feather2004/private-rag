"""Streamlit 前端：登录、会话/文档侧边栏、流式聊天区。"""
import json
import os

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
TIMEOUT = httpx.Timeout(180.0, connect=10.0)
STREAM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)

st.set_page_config(page_title="企业私有文档 RAG 平台", page_icon="📚", layout="wide")

for _key, _default in (
    ("token", None),
    ("username", None),
    ("role", "user"),
    ("conversation_id", None),
):
    if _key not in st.session_state:
        st.session_state[_key] = _default


def clear_login() -> None:
    st.session_state.token = None
    st.session_state.username = None
    st.session_state.role = "user"
    st.session_state.conversation_id = None


def auth_headers() -> dict:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def api(method: str, path: str, **kwargs):
    """统一请求后端；401 时清理登录态。"""
    try:
        with httpx.Client(base_url=API_BASE, timeout=TIMEOUT, headers=auth_headers()) as client:
            resp = client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"无法连接后端（{API_BASE}）：{exc}")
        st.stop()

    if resp.status_code == 401:
        clear_login()
        st.warning("登录已失效，请重新登录")
        st.rerun()

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        st.error(f"请求失败（{resp.status_code}）：{detail}")
        return None

    return resp.json()


# ------------------------------------------------------------------ 登录页
if not st.session_state.token:
    st.title("📚 企业私有文档 RAG 平台")
    st.caption("上传企业文档，基于私有知识库提问，回答附带原文来源。")

    left, mid, right = st.columns([1, 1.2, 1])
    with mid:
        with st.form("login_form"):
            username = st.text_input("用户名", value="admin")
            password = st.text_input("密码", type="password")
            submitted = st.form_submit_button("登录", use_container_width=True)

        if submitted:
            try:
                resp = httpx.post(
                    f"{API_BASE}/api/auth/login",
                    json={"username": username, "password": password},
                    timeout=15,
                )
            except httpx.HTTPError as exc:
                st.error(f"无法连接后端：{exc}")
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.token = data["access_token"]
                    st.session_state.username = data["username"]
                    st.session_state.role = data.get("role", "user")
                    st.session_state.conversation_id = None
                    st.rerun()
                else:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except Exception:
                        detail = resp.text
                    st.error(f"登录失败：{detail}")
    st.stop()


# ------------------------------------------------------------------ 侧边栏
with st.sidebar:
    role_label = "管理员" if st.session_state.role == "admin" else "普通用户"
    st.subheader(f"👤 {st.session_state.username}")
    st.caption(f"角色：{role_label}")
    if st.button("退出登录", use_container_width=True):
        clear_login()
        st.rerun()

    st.divider()
    st.subheader("💬 会话")
    conversations = api("GET", "/api/chat/conversations") or []
    options = [0] + [c["id"] for c in conversations]
    labels = {0: "➕ 新建会话"}
    for c in conversations:
        labels[c["id"]] = c["title"][:28] or "未命名会话"

    current = st.session_state.conversation_id or 0
    index = options.index(current) if current in options else 0
    choice = st.selectbox(
        "切换会话",
        options,
        index=index,
        format_func=lambda cid: labels[cid],
        label_visibility="collapsed",
    )
    if choice != current:
        st.session_state.conversation_id = choice or None
        st.rerun()

    st.divider()
    st.subheader("📄 知识库文档")
    uploaded = st.file_uploader(
        "上传文档（PDF / DOCX / TXT / MD）", type=["pdf", "docx", "txt", "md"]
    )
    is_public = st.checkbox("公开给所有用户可见", value=False)
    if uploaded is not None and st.button("上传并入库", use_container_width=True):
        result = api(
            "POST",
            "/api/documents/upload",
            files={
                "file": (
                    uploaded.name,
                    uploaded.getvalue(),
                    uploaded.type or "application/octet-stream",
                )
            },
            data={"is_public": "true" if is_public else "false"},
        )
        if result is not None:
            if result["status"] == "ready":
                st.success(f"{result['filename']} 内容未变化，已跳过重复入库")
            else:
                st.success(f"已上传：{result['filename']}，正在后台入库")
            st.rerun()

    documents = api("GET", "/api/documents/") or []
    groups = api("GET", "/api/groups") or []
    group_names = {g["id"]: g["name"] for g in groups}
    if not documents:
        st.caption("还没有文档，先上传一份吧。")

    status_labels = {
        "pending": "⏳ 待入库",
        "processing": "⚙️ 入库中",
        "ready": "✅ 已就绪",
        "failed": "❌ 失败",
    }
    for doc in documents:
        label = status_labels.get(doc["status"], doc["status"])
        visible = "🌐 公开" if doc.get("is_public") else "🔒 私有"
        with st.expander(f"{doc['filename']} · {label}", expanded=doc["status"] == "failed"):
            st.caption(
                f"{visible} · 大小 {doc['size'] / 1024:.1f} KB · 片段 {doc['chunk_count']} · {doc['created_at']}"
            )
            if doc.get("error"):
                st.error(doc["error"])
            cur_gid = doc.get("group_id")
            gopts = [g["id"] for g in groups]
            if cur_gid is not None and cur_gid not in gopts:
                gopts = [cur_gid] + gopts
            sel_gid = st.selectbox(
                "分组",
                gopts,
                index=gopts.index(cur_gid) if cur_gid in gopts else 0,
                format_func=lambda x: group_names.get(x, f"未知({x})"),
                key=f"grp_{doc['id']}",
            )
            if sel_gid != cur_gid:
                moved = api(
                    "POST", f"/api/documents/{doc['id']}/group", json={"group_id": sel_gid}
                )
                if moved is not None:
                    st.rerun()
            col1, col2 = st.columns(2)
            if col1.button("重索引", key=f"reindex_{doc['id']}", use_container_width=True):
                data = api("POST", f"/api/documents/{doc['id']}/reindex")
                if data is not None:
                    if data["status"] == "ready":
                        st.toast("内容未变化，已跳过重复入库")
                    st.rerun()
            if col2.button("删除", key=f"delete_{doc['id']}", use_container_width=True):
                if api("DELETE", f"/api/documents/{doc['id']}") is not None:
                    st.rerun()

    if st.session_state.role == "admin":
        st.divider()
        st.subheader("📁 分组管理")
        with st.form("new_group_form"):
            new_group = st.text_input("新建分组名", key="new_group_name")
            if st.form_submit_button("创建分组", use_container_width=True):
                if new_group.strip():
                    created = api("POST", "/api/groups", json={"name": new_group})
                    if created is not None:
                        st.rerun()
        for g in groups:
            with st.expander(f"{g['name']}（{g.get('doc_count', 0)} 篇）"):
                with st.form(f"rename_group_{g['id']}"):
                    rn = st.text_input("新名称", value=g["name"], key=f"rn_{g['id']}")
                    if st.form_submit_button("重命名"):
                        if rn.strip():
                            api("PUT", f"/api/groups/{g['id']}", json={"name": rn})
                            st.rerun()
                if st.button("删除分组", key=f"delg_{g['id']}", use_container_width=True):
                    if api("DELETE", f"/api/groups/{g['id']}") is not None:
                        st.rerun()

    if st.session_state.role == "admin":
        st.divider()
        with st.expander("👥 创建用户"):
            with st.form("create_user_form"):
                new_user = st.text_input("用户名")
                new_pass = st.text_input("密码", type="password")
                new_role = st.selectbox("角色", ["user", "admin"])
                if st.form_submit_button("创建", use_container_width=True):
                    if not new_user or len(new_pass) < 6:
                        st.warning("用户名不能为空，密码至少 6 位")
                    else:
                        data = api(
                            "POST",
                            "/api/auth/users",
                            json={
                                "username": new_user,
                                "password": new_pass,
                                "role": new_role,
                            },
                        )
                        if data is not None:
                            st.success(f"已创建用户 {data['username']}（{data['role']}）")

        with st.expander("📊 运行指标（近 7 天）"):
            metrics = api("GET", "/api/metrics/summary") or {}
            if metrics:
                c1, c2 = st.columns(2)
                c1.metric("提问数", metrics.get("total", 0))
                c2.metric("命中率", f"{metrics.get('hit_rate', 0) * 100:.0f}%")
                c3, c4 = st.columns(2)
                c3.metric("平均耗时", f"{metrics.get('avg_total_ms', 0) / 1000:.1f}s")
                ttft = metrics.get("avg_ttft_ms", 0)
                c4.metric("平均首字", f"{ttft / 1000:.1f}s" if ttft else "—")

        quality = api("GET", "/api/metrics/quality?days=7") or {}
        with st.expander("⚠️ 未命中问题（近 7 天）"):
            nh = quality.get("no_hit_top") or []
            if nh:
                for it in nh:
                    st.markdown(f"- {it['question']}（{it['count']} 次）")
            else:
                st.caption("暂无未命中问题")
        with st.expander("📊 质量分析（近 7 天）"):
            cq1, cq2 = st.columns(2)
            cq1.metric("总提问", quality.get("total_queries", 0))
            cq2.metric("平均命中", quality.get("avg_hit_count", 0))
            fd = quality.get("feedback_distribution") or {}
            likes = fd.get("1", fd.get(1, 0))
            dislikes = fd.get("-1", fd.get(-1, 0))
            unrated = quality.get("unrated", 0)
            st.markdown(f"反馈：👍 {likes} · 👎 {dislikes} · 未评 {unrated}")
            st.markdown("**引用最多文档**")
            for d in (quality.get("top_cited_docs") or [])[:5]:
                st.markdown(f"- {d['source']}（{d['count']}）")


# ------------------------------------------------------------------ 聊天区
st.title("📚 企业私有文档 RAG 平台")
st.caption("回答只基于你可见的企业私有文档；知识库没有的内容会明确说明。")

messages = []
if st.session_state.conversation_id:
    messages = (
        api(
            "GET",
            f"/api/chat/conversations/{st.session_state.conversation_id}/messages",
        )
        or []
    )


def _source_location(item: dict) -> str:
    page = item.get("page")
    if page is None:
        return ""
    src = (item.get("source") or "").lower()
    if src.endswith(".pdf"):
        return f" · 第 {page} 页"
    if src.endswith(".docx"):
        return f" · 第 {page} 段"
    return f" · 第 {page} 行"


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 参考来源（{len(sources)}）", expanded=False):
        for i, item in enumerate(sources, 1):
            ci = item.get("chunk_index")
            ci_str = f" · 片段 {ci}" if ci is not None else ""
            title = (
                f"**{i}. {item['source']}**{_source_location(item)}{ci_str} "
                f"· 相关度 {item['score']:.3f}"
            )
            with st.expander(title, expanded=False):
                st.markdown(item["content"])


def render_feedback(message: dict) -> None:
    mid = message.get("id")
    if not mid or message.get("role") != "assistant":
        return
    fb = message.get("feedback")
    c1, c2, c3 = st.columns([1, 1, 4])
    with c1:
        if st.button("👍", key=f"like_{mid}", help="这条回答有帮助"):
            api(
                "POST",
                f"/api/chat/messages/{mid}/feedback",
                json={"feedback": 0 if fb == 1 else 1},
            )
            st.rerun()
    with c2:
        if st.button("👎", key=f"dislike_{mid}", help="这条回答没帮助"):
            api(
                "POST",
                f"/api/chat/messages/{mid}/feedback",
                json={"feedback": 0 if fb == -1 else -1},
            )
            st.rerun()
    with c3:
        if fb == 1:
            st.caption("👍 已标记有帮助")
        elif fb == -1:
            st.caption("👎 已标记无帮助")


for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources") or [])
        render_feedback(message)

if not messages:
    st.info("先在左侧上传文档，等状态变为「已就绪」后开始提问。")


def stream_chat(question: str, group_ids=None) -> tuple[list[dict], str]:
    """流式接收 SSE，边收边渲染，返回 (来源, 完整回答)。"""
    sources: list[dict] = []
    text = ""
    placeholder = st.empty()

    try:
        with httpx.Client(
            base_url=API_BASE, timeout=STREAM_TIMEOUT, headers=auth_headers()
        ) as client:
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={
                    "question": question,
                    "conversation_id": st.session_state.conversation_id,
                    "group_ids": group_ids,
                },
            ) as resp:
                if resp.status_code == 401:
                    clear_login()
                    st.warning("登录已失效，请重新登录")
                    st.rerun()
                if resp.status_code >= 400:
                    detail = resp.read().decode("utf-8", "ignore")
                    st.error(f"请求失败（{resp.status_code}）：{detail}")
                    return [], ""

                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    kind = event.get("type")
                    if kind == "sources":
                        sources = event.get("sources") or []
                    elif kind == "delta":
                        text += event.get("text", "")
                        placeholder.markdown(text + "▌")
                    elif kind == "done":
                        st.session_state.conversation_id = event.get(
                            "conversation_id", st.session_state.conversation_id
                        )
                    elif kind == "error":
                        st.error(event.get("message", "问答失败"))
    except httpx.HTTPError as exc:
        st.error(f"无法连接后端（{API_BASE}）：{exc}")

    placeholder.markdown(text if text else "（无输出）")
    return sources, text


all_group_ids = [g["id"] for g in groups] if groups else []
scope = st.multiselect(
    "🔍 检索范围（不选 = 全部可见分组）",
    all_group_ids,
    default=all_group_ids,
    format_func=lambda gid: next((g["name"] for g in groups if g["id"] == gid), str(gid)),
    key="scope_group_ids",
)
scope_group_ids = scope if (scope and set(scope) != set(all_group_ids)) else None

question = st.chat_input("向企业知识库提问…")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources, _ = stream_chat(question, scope_group_ids)
        render_sources(sources)

    st.rerun()
