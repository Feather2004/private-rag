"""SQLite 数据访问层：5 张表 + 密码哈希 + 审计日志。"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from passlib.context import CryptContext

from backend.config import ensure_dirs, settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_conn():
    conn = sqlite3.connect(settings.sqlite_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def hash_password(password: str) -> str:
    return pwd_context.hash(password[:72])


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return pwd_context.verify(password[:72], password_hash)
    except ValueError:
        return False


def init_db() -> None:
    """建表 + 按 .env 的 ADMIN_USER/ADMIN_PASS 初始化管理员。"""
    ensure_dirs()
    with get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                path TEXT NOT NULL,
                size INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                owner_id INTEGER,
                is_public INTEGER NOT NULL DEFAULT 0,
                file_hash TEXT,
                group_id INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_groups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                owner_id INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                feedback INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                action TEXT NOT NULL,
                target TEXT,
                duration_ms INTEGER NOT NULL DEFAULT 0,
                success INTEGER NOT NULL DEFAULT 1,
                detail TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS query_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                question TEXT,
                hit_count INTEGER NOT NULL DEFAULT 0,
                ttft_ms INTEGER NOT NULL DEFAULT 0,
                total_ms INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_metrics_created ON query_metrics(created_at);

            CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);
            CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);
            """
        )

        _ensure_columns(conn)

        row = conn.execute(
            "SELECT id FROM users WHERE username = ?", (settings.admin_user,)
        ).fetchone()
        if row is None:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (settings.admin_user, hash_password(settings.admin_pass), _now()),
            )
            admin_id = int(cur.lastrowid)
        else:
            admin_id = int(row["id"])
            conn.execute(
                "UPDATE users SET role = 'admin' WHERE id = ?", (admin_id,)
            )

        # 历史文档归属管理员并默认公开，避免升级后不可见
        conn.execute(
            "UPDATE documents SET owner_id = ?, is_public = 1 WHERE owner_id IS NULL",
            (admin_id,),
        )

        # 分组迁移：确保「未分组」存在，把未归组的存量文档移入
        _ensure_default_group(conn, admin_id)


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """为旧库补齐新增字段。"""
    def columns(table: str) -> set[str]:
        return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}

    if "role" not in columns("users"):
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
    if "owner_id" not in columns("documents"):
        conn.execute("ALTER TABLE documents ADD COLUMN owner_id INTEGER")
    if "is_public" not in columns("documents"):
        conn.execute(
            "ALTER TABLE documents ADD COLUMN is_public INTEGER NOT NULL DEFAULT 0"
        )
    if "file_hash" not in columns("documents"):
        conn.execute("ALTER TABLE documents ADD COLUMN file_hash TEXT")
    if "feedback" not in columns("messages"):
        conn.execute("ALTER TABLE messages ADD COLUMN feedback INTEGER")
    if "group_id" not in columns("documents"):
        conn.execute("ALTER TABLE documents ADD COLUMN group_id INTEGER")


def _ensure_default_group(conn: sqlite3.Connection, admin_id: int) -> int:
    """确保「未分组」存在，并把 group_id 为空的文档归入；返回默认组 id。"""
    row = conn.execute(
        "SELECT id FROM document_groups WHERE name = '未分组' AND owner_id = ?",
        (admin_id,),
    ).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO document_groups (name, owner_id, created_at) VALUES ('未分组', ?, ?)",
            (admin_id, _now()),
        )
        group_id = int(cur.lastrowid)
    else:
        group_id = int(row["id"])
    conn.execute(
        "UPDATE documents SET group_id = ? WHERE group_id IS NULL", (group_id,)
    )
    return group_id


# ---------------------------------------------------------------- users
def get_user_by_username(username: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
    return dict(row) if row else None


def get_user(user_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def create_user(username: str, password: str, role: str = "user") -> int:
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (username, hash_password(password), role, _now()),
            )
            return int(cur.lastrowid)
    except sqlite3.IntegrityError:
        raise ValueError("用户名已存在")


# ------------------------------------------------------------ documents
def create_document(
    filename: str,
    stored_name: str,
    path: str,
    size: int,
    owner_id: Optional[int] = None,
    is_public: bool = False,
    file_hash: Optional[str] = None,
) -> int:
    now = _now()
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO documents
               (filename, stored_name, path, size, status, chunk_count, owner_id, is_public, file_hash, created_at, updated_at)
               VALUES (?, ?, ?, ?, 'pending', 0, ?, ?, ?, ?, ?)""",
            (filename, stored_name, path, size, owner_id, 1 if is_public else 0, file_hash, now, now),
        )
        return int(cur.lastrowid)


def update_document(
    doc_id: int,
    status: Optional[str] = None,
    chunk_count: Optional[int] = None,
    error: Optional[str] = None,
    file_hash: Optional[str] = None,
) -> None:
    fields, values = ["updated_at = ?"], [_now()]
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if chunk_count is not None:
        fields.append("chunk_count = ?")
        values.append(chunk_count)
    if error is not None:
        fields.append("error = ?")
        values.append(error)
    if file_hash is not None:
        fields.append("file_hash = ?")
        values.append(file_hash)
    values.append(doc_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", values)


def update_document_source(
    doc_id: int, stored_name: str, path: str, size: int, file_hash: str
) -> None:
    with get_conn() as conn:
        conn.execute(
            """UPDATE documents
               SET stored_name = ?, path = ?, size = ?, file_hash = ?, updated_at = ?
               WHERE id = ?""",
            (stored_name, path, size, file_hash, _now(), doc_id),
        )


def resolve_document_path(doc: dict[str, Any]) -> str:
    """兼容历史绝对路径：优先原路径，其次按 upload_dir/stored_name 解析。"""
    raw = doc.get("path") or ""
    if raw and Path(raw).exists():
        return raw
    candidate = Path(settings.upload_dir) / (doc.get("stored_name") or "")
    if doc.get("stored_name") and candidate.exists():
        return str(candidate)
    return raw


def set_document_visibility(doc_id: int, is_public: bool) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE documents SET is_public = ?, updated_at = ? WHERE id = ?",
            (1 if is_public else 0, _now(), doc_id),
        )


def get_document(doc_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def get_document_by_filename(filename: str) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE filename = ? ORDER BY id DESC LIMIT 1",
            (filename,),
        ).fetchone()
    return dict(row) if row else None


def list_documents(user_id: int, is_admin: bool = False) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if is_admin:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM documents
                   WHERE is_public = 1 OR owner_id = ?
                   ORDER BY id DESC""",
                (user_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def visible_sources(user_id: int, is_admin: bool = False) -> Optional[list[str]]:
    """当前用户可检索的文件名；管理员返回 None 表示不过滤。"""
    if is_admin:
        return None
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT filename FROM documents
               WHERE is_public = 1 OR owner_id = ?""",
            (user_id,),
        ).fetchall()
    return [r["filename"] for r in rows]


def delete_document(doc_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


# --------------------------------------------------------- conversations
def create_conversation(user_id: int, title: str) -> int:
    now = _now()
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user_id, title[:50], now, now),
        )
        return int(cur.lastrowid)


def list_conversations(user_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return dict(row) if row else None


def touch_conversation(conversation_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_now(), conversation_id),
        )


def add_message(
    conversation_id: int,
    role: str,
    content: str,
    sources: Optional[list[dict[str, Any]]] = None,
) -> int:
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                conversation_id,
                role,
                content,
                json.dumps(sources, ensure_ascii=False) if sources else None,
                _now(),
            ),
        )
        return int(cur.lastrowid)


def list_messages(conversation_id: int) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        ).fetchall()
    messages = []
    for row in rows:
        item = dict(row)
        item["sources"] = json.loads(item["sources"]) if item.get("sources") else []
        messages.append(item)
    return messages


def recent_messages(conversation_id: int, limit: int = 6) -> list[dict[str, Any]]:
    """取会话最近 N 条消息（按时间正序），用于多轮上下文。"""
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT role, content FROM messages
               WHERE conversation_id = ?
               ORDER BY id DESC LIMIT ?""",
            (conversation_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


# ------------------------------------------------------------- metrics
def record_metric(
    user_id: Optional[int],
    question: str,
    hit_count: int,
    ttft_ms: int,
    total_ms: int,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO query_metrics
               (user_id, question, hit_count, ttft_ms, total_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_id, question[:200], hit_count, ttft_ms, total_ms, _now()),
        )


def metrics_summary(
    user_id: Optional[int] = None, is_admin: bool = False, days: int = 7
) -> dict[str, Any]:
    where = "created_at >= datetime('now', 'localtime', ?)"
    params: list[Any] = [f"-{max(days - 1, 0)} days"]
    if not is_admin and user_id is not None:
        where += " AND user_id = ?"
        params.append(user_id)
    with get_conn() as conn:
        row = conn.execute(
            f"""SELECT COUNT(*) AS total,
                       COALESCE(SUM(CASE WHEN hit_count = 0 THEN 1 ELSE 0 END), 0) AS no_hit,
                       COALESCE(AVG(total_ms), 0) AS avg_total_ms,
                       COALESCE(AVG(CASE WHEN ttft_ms > 0 THEN ttft_ms END), 0) AS avg_ttft_ms
                FROM query_metrics WHERE {where}""",
            params,
        ).fetchone()
    total = int(row["total"] or 0)
    no_hit = int(row["no_hit"] or 0)
    return {
        "days": days,
        "total": total,
        "no_hit": no_hit,
        "hit_rate": round((total - no_hit) / total, 4) if total else 0.0,
        "avg_total_ms": int(row["avg_total_ms"] or 0),
        "avg_ttft_ms": int(row["avg_ttft_ms"] or 0),
    }


# ------------------------------------------------------------- audit
def log_action(
    user_id: Optional[int],
    action: str,
    target: Optional[str] = None,
    duration_ms: int = 0,
    success: bool = True,
    detail: Optional[str] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO audit_logs (user_id, action, target, duration_ms, success, detail, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (user_id, action, target, duration_ms, 1 if success else 0, detail, _now()),
        )


# --------------------------------------------------------- message feedback
def get_message(message_id: int) -> Optional[dict[str, Any]]:
    """取消息及其所属会话的 owner_id（用于反馈鉴权）。"""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT m.*, c.user_id AS owner_id FROM messages m "
            "JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ?",
            (message_id,),
        ).fetchone()
    return dict(row) if row else None


def set_message_feedback(message_id: int, feedback: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE messages SET feedback = ? WHERE id = ?", (feedback, message_id)
        )


# ------------------------------------------------------------- groups
def list_groups(user_id: int, is_admin: bool = False) -> list[dict[str, Any]]:
    """用户可见分组：自己创建的 + 含可见文档的；管理员看全部。"""
    with get_conn() as conn:
        if is_admin:
            rows = conn.execute(
                """SELECT g.*,
                          (SELECT COUNT(*) FROM documents d WHERE d.group_id = g.id) AS doc_count
                   FROM document_groups g ORDER BY g.id ASC"""
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT g.*,
                          (SELECT COUNT(*) FROM documents d WHERE d.group_id = g.id) AS doc_count
                   FROM document_groups g
                   WHERE g.owner_id = ?
                      OR EXISTS (
                          SELECT 1 FROM documents d
                          WHERE d.group_id = g.id
                            AND (d.is_public = 1 OR d.owner_id = ?))
                   ORDER BY g.id ASC""",
                (user_id, user_id),
            ).fetchall()
    return [dict(r) for r in rows]


def get_group(group_id: int) -> Optional[dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM document_groups WHERE id = ?", (group_id,)
        ).fetchone()
    return dict(row) if row else None


def create_group(name: str, owner_id: int) -> int:
    name = (name or "").strip()
    if not name:
        raise ValueError("分组名不能为空")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO document_groups (name, owner_id, created_at) VALUES (?, ?, ?)",
            (name, owner_id, _now()),
        )
        return int(cur.lastrowid)


def rename_group(group_id: int, name: str) -> None:
    name = (name or "").strip()
    if not name:
        raise ValueError("分组名不能为空")
    with get_conn() as conn:
        conn.execute(
            "UPDATE document_groups SET name = ? WHERE id = ?", (name, group_id)
        )


def count_group_docs(group_id: int) -> int:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE group_id = ?", (group_id,)
        ).fetchone()
    return int(row["c"] or 0)


def delete_group(group_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM document_groups WHERE id = ?", (group_id,))


def set_document_group(doc_id: int, group_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE documents SET group_id = ?, updated_at = ? WHERE id = ?",
            (group_id, _now(), doc_id),
        )


# ---------------------------------------------------- badcases / quality
def list_badcases(days: int = 7, limit: int = 20) -> list[dict[str, Any]]:
    """未命中问题（hit_count=0），按出现次数倒序。"""
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT question, COUNT(*) AS cnt, MAX(created_at) AS last_at
               FROM query_metrics
               WHERE hit_count = 0 AND question IS NOT NULL
                 AND created_at >= datetime('now', 'localtime', ?)
               GROUP BY question
               ORDER BY cnt DESC, last_at DESC
               LIMIT ?""",
            (f"-{max(days - 1, 0)} days", limit),
        ).fetchall()
    return [dict(r) for r in rows]


def metrics_quality(days: int = 7) -> dict[str, Any]:
    """质量看板统计：未命中 Top、反馈分布、引用 Top、平均命中数。"""
    window = f"-{max(days - 1, 0)} days"
    with get_conn() as conn:
        no_hit = conn.execute(
            """SELECT question, COUNT(*) AS cnt, MAX(created_at) AS last_at
               FROM query_metrics
               WHERE hit_count = 0 AND question IS NOT NULL
                 AND created_at >= datetime('now', 'localtime', ?)
               GROUP BY question ORDER BY cnt DESC, last_at DESC LIMIT 10""",
            (window,),
        ).fetchall()
        no_hit_top = [
            {"question": r["question"], "count": int(r["cnt"]), "last_at": r["last_at"]}
            for r in no_hit
        ]

        fb = conn.execute(
            """SELECT feedback, COUNT(*) AS cnt FROM messages
               WHERE feedback IS NOT NULL AND created_at >= datetime('now', 'localtime', ?)
               GROUP BY feedback""",
            (window,),
        ).fetchall()
        feedback_distribution = {int(r["feedback"]): int(r["cnt"]) for r in fb}
        unrated = int(
            conn.execute(
                """SELECT COUNT(*) AS c FROM messages
                   WHERE role = 'assistant' AND feedback IS NULL
                     AND created_at >= datetime('now', 'localtime', ?)""",
                (window,),
            ).fetchone()["c"]
            or 0
        )

        agg = conn.execute(
            """SELECT COUNT(*) AS total, COALESCE(AVG(hit_count), 0) AS avg_hit
               FROM query_metrics WHERE created_at >= datetime('now', 'localtime', ?)""",
            (window,),
        ).fetchone()

        cited: dict[str, int] = {}
        msg_rows = conn.execute(
            "SELECT sources FROM messages WHERE sources IS NOT NULL "
            "AND created_at >= datetime('now', 'localtime', ?)",
            (window,),
        ).fetchall()
        for r in msg_rows:
            try:
                sources = json.loads(r["sources"])
            except (TypeError, ValueError):
                continue
            if not isinstance(sources, list):
                continue
            for s in sources:
                if isinstance(s, dict):
                    src = s.get("source")
                    if src:
                        cited[src] = cited.get(src, 0) + 1
        top_cited = sorted(cited.items(), key=lambda x: x[1], reverse=True)[:10]
        top_cited_docs = [{"source": k, "count": v} for k, v in top_cited]

    return {
        "days": days,
        "no_hit_top": no_hit_top,
        "feedback_distribution": feedback_distribution,
        "top_cited_docs": top_cited_docs,
        "avg_hit_count": round(float(agg["avg_hit"] or 0), 2),
        "total_queries": int(agg["total"] or 0),
        "unrated": unrated,
    }
