"""SQLite 持久化 - 会谈历史记录"""
import json
import sqlite3
import os
import threading
import uuid
from contextlib import closing
from pathlib import Path
from cryptography.fernet import Fernet
from datetime import datetime
from typing import List, Optional, Dict, Any

DB_PATH = os.environ.get(
    "MULTI_CHAT_DB_PATH",
    os.path.join(os.path.dirname(__file__), "..", "meetings.db"),
)

# 写操作锁：防止 SQLite 并发写入竞态
_db_lock = threading.Lock()


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # WAL 模式：允许并发读写，减少 "database is locked" 错误
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA secure_delete=ON")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _cipher(conn):
    path = Path(os.environ.get("MULTI_CHAT_KEY_FILE", DB_PATH + ".key"))
    if not path.exists():
        if conn.execute("SELECT 1 FROM meeting_credentials LIMIT 1").fetchone():
            raise RuntimeError("会议密钥文件缺失，请从备份恢复")
        # Called inside a SQLite write transaction when creating the first key.
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
            out.write(Fernet.generate_key())
            out.flush()
            os.fsync(out.fileno())
    return Fernet(path.read_bytes())


def _separate_credentials(data):
    """Copy only configuration containers. Never mutate the live meeting."""
    clean = dict(data)
    secrets = {}
    def config(value, slot):
        if not value:
            return value
        public = dict(value)
        private = {k: public.pop(k) for k in ("apiKey", "api_key") if k in public}
        if any(private.values()):
            secrets[slot] = private
        return public

    def role(value, slot):
        result = dict(value)
        if "model_config" in result:
            result["model_config"] = config(result["model_config"], slot)
        return result

    clean["host_config"] = role(data["host_config"], "host")
    clean["guests_config"] = [role(g, f"guest:{i}") for i, g in enumerate(data["guests_config"])]
    clean["embedding_config"] = config(data.get("embedding_config"), "embedding")
    if clean.pop("tavily_key", None):
        secrets["tavily"] = data["tavily_key"]
    return clean, secrets


def _store_credentials(conn, meeting_id, secrets):
    if secrets:
        token = _cipher(conn).encrypt(json.dumps(secrets).encode())
        conn.execute("INSERT OR REPLACE INTO meeting_credentials VALUES (?, ?)", (meeting_id, token))
    else:
        conn.execute("DELETE FROM meeting_credentials WHERE meeting_id=?", (meeting_id,))


def _migrate_credentials(conn):
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("""CREATE TABLE IF NOT EXISTS meeting_credentials (
        meeting_id TEXT PRIMARY KEY REFERENCES meeting_records(id) ON DELETE CASCADE,
        ciphertext BLOB NOT NULL)""")
    if conn.execute("PRAGMA user_version").fetchone()[0] >= 1:
        return
    for row in conn.execute("SELECT * FROM meeting_records"):
        record = _row_to_dict(row)
        clean, secrets = _separate_credentials(record)
        _store_credentials(conn, row["id"], secrets)
        summary = record.get("summary")
        history = record.get("history") or []
        if not summary and record["state"] == "ended" and history and history[-1].get("speaker_type") == "host":
            summary = history[-1]["content"]
        conn.execute("""UPDATE meeting_records SET host_config=?, guests_config=?,
            embedding_config=?, tavily_key=NULL, summary=? WHERE id=?""", (
            json.dumps(clean["host_config"]), json.dumps(clean["guests_config"]),
            json.dumps(clean["embedding_config"]) if clean["embedding_config"] else None,
            summary, row["id"]))
    conn.execute("PRAGMA user_version=1")


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS meeting_records (
            id TEXT PRIMARY KEY,
            topic TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'ended',
            host_config TEXT NOT NULL,       -- JSON
            guests_config TEXT NOT NULL,     -- JSON
            history TEXT NOT NULL DEFAULT '[]',  -- JSON 消息列表
            summary TEXT,                    -- 总结内容
            agenda TEXT,                     -- JSON 议程
            materials TEXT,                  -- JSON [{name, content}]
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS meeting_records_recent ON meeting_records(updated_at DESC, id DESC)")
    # 兼容旧表：materials 列不存在时自动添加
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN materials TEXT")
        conn.commit()
    except Exception:
        pass
    # 兼容旧表：host_style 列不存在时自动添加
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN host_style TEXT DEFAULT 'neutral'")
        conn.commit()
    except Exception:
        pass
    # 兼容旧表：embedding_config 列不存在时自动添加
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN embedding_config TEXT")
        conn.commit()
    except Exception:
        pass
    # 兼容旧表：tavily_key 列不存在时自动添加
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN tavily_key TEXT")
        conn.commit()
    except Exception:
        pass
    # 兼容旧表：discussion_title 列不存在时自动添加（话题拆分：标题）
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN discussion_title TEXT")
        conn.commit()
    except Exception:
        pass
    # 兼容旧表：topic_content 列不存在时自动添加（话题拆分：内容）
    try:
        conn.execute("ALTER TABLE meeting_records ADD COLUMN topic_content TEXT")
        conn.commit()
    except Exception:
        pass
    conn.commit()
    with closing(conn), conn:
        _migrate_credentials(conn)


def upsert_record(meeting_id: str, data: dict):
    """插入或更新会谈记录"""
    data, secrets = _separate_credentials(data)
    with _db_lock, closing(get_conn()) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        now = datetime.now().isoformat()
        existing = conn.execute("SELECT id FROM meeting_records WHERE id=?", (meeting_id,)).fetchone()
        materials_json = json.dumps(data.get("materials") or [], ensure_ascii=False)
        if existing:
            conn.execute("""
                UPDATE meeting_records
                SET topic=?, state=?, host_config=?, guests_config=?,
                    history=?, summary=?, agenda=?, materials=?, host_style=?,
                    embedding_config=?, tavily_key=?, discussion_title=?, topic_content=?, updated_at=?
                WHERE id=?
            """, (
                data["topic"], data["state"],
                json.dumps(data["host_config"], ensure_ascii=False),
                json.dumps(data["guests_config"], ensure_ascii=False),
                json.dumps(data["history"], ensure_ascii=False),
                data.get("summary"),
                json.dumps(data.get("agenda"), ensure_ascii=False) if data.get("agenda") else None,
                materials_json,
                data.get("host_style", "neutral"),
                json.dumps(data.get("embedding_config"), ensure_ascii=False) if data.get("embedding_config") else None,
                data.get("tavily_key"),
                data.get("discussion_title"),
                data.get("topic_content"),
                now, meeting_id
            ))
        else:
            conn.execute("""
                INSERT INTO meeting_records
                    (id, topic, state, host_config, guests_config, history, summary, agenda, materials, host_style, embedding_config, tavily_key, discussion_title, topic_content, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                meeting_id, data["topic"], data["state"],
                json.dumps(data["host_config"], ensure_ascii=False),
                json.dumps(data["guests_config"], ensure_ascii=False),
                json.dumps(data["history"], ensure_ascii=False),
                data.get("summary"),
                json.dumps(data.get("agenda"), ensure_ascii=False) if data.get("agenda") else None,
                materials_json,
                data.get("host_style", "neutral"),
                json.dumps(data.get("embedding_config"), ensure_ascii=False) if data.get("embedding_config") else None,
                data.get("tavily_key"),
                data.get("discussion_title"),
                data.get("topic_content"),
                data.get("created_at", now), now
            ))
        _store_credentials(conn, meeting_id, secrets)


def get_record(meeting_id: str, *, with_credentials=False) -> Optional[dict]:
    with closing(get_conn()) as conn, conn:
        conn.execute("BEGIN")
        row = conn.execute("SELECT * FROM meeting_records WHERE id=?", (meeting_id,)).fetchone()
        if not row:
            return None
        record = _row_to_dict(row)
        if not with_credentials:
            return record
        row = conn.execute("SELECT ciphertext FROM meeting_credentials WHERE meeting_id=?", (meeting_id,)).fetchone()
        if row:
            keys = json.loads(_cipher(conn).decrypt(row[0]))
            for i, guest in enumerate(record["guests_config"]):
                if f"guest:{i}" in keys:
                    guest["model_config"].update(keys[f"guest:{i}"])
            if "host" in keys:
                record["host_config"]["model_config"].update(keys["host"])
            if "embedding" in keys:
                record["embedding_config"] = {**(record["embedding_config"] or {}), **keys["embedding"]}
            record["tavily_key"] = keys.get("tavily")
        return record


def list_records(limit: int = 50, offset: int = 0, q: str = "") -> List[dict]:
    """Page public summaries. Search the same fields the archive displays, before LIMIT."""
    query = q.strip().casefold()
    with closing(get_conn()) as conn:
        conn.create_function("fold", 1, lambda value: (value or "").casefold())
        rows = conn.execute("""
            WITH summaries AS (
                SELECT id, topic, discussion_title, state, created_at, updated_at,
                       host_config, guests_config, coalesce(summary, '') <> '' AS has_summary,
                       json_array_length(history) AS msg_count,
                       (SELECT coalesce(json_extract(m.value, '$.speaker_name'), '') || '：' ||
                               substr(json_extract(m.value, '$.content'), 1, 40)
                          FROM json_each(r.history) AS m
                         WHERE json_extract(m.value, '$.speaker_type') <> 'user'
                         ORDER BY m.key DESC LIMIT 1) AS preview
                  FROM meeting_records AS r
            )
            SELECT * FROM summaries
             WHERE :q = '' OR instr(fold(discussion_title), :q) OR instr(fold(topic), :q)
                OR instr(fold(json_extract(host_config, '$.name')), :q)
                OR EXISTS (SELECT 1 FROM json_each(guests_config) AS g
                            WHERE instr(fold(json_extract(g.value, '$.name')), :q))
                OR instr(fold(preview), :q)
             ORDER BY updated_at DESC, id DESC LIMIT :limit OFFSET :offset
        """, {"q": query, "limit": limit, "offset": offset}).fetchall()
    return [{**row, "host_config": json.loads(row["host_config"]),
             "guests_config": json.loads(row["guests_config"])} for row in rows]


def delete_record(meeting_id: str):
    with _db_lock:
        conn = get_conn()
        conn.execute("DELETE FROM meeting_records WHERE id=?", (meeting_id,))
        conn.commit()
        conn.close()


def _row_to_dict(row) -> dict:
    d = dict(row)
    for key in ("host_config", "guests_config", "history", "agenda", "materials", "embedding_config"):
        if d.get(key):
            try:
                d[key] = json.loads(d[key])
            except Exception:
                pass
        else:
            d[key] = [] if key in ("history", "guests_config", "materials") else None
    # Legacy meetings have no message IDs. Use the same ID for viewing and
    # rebuilding a record, then persist it on the next save.
    for index, message in enumerate(d["history"]):
        if not message.get("id"):
            message["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"multi-chat:{d['id']}:{index}"))
    # host_style 默认值
    if not d.get("host_style"):
        d["host_style"] = "neutral"
    return d


# 初始化
init_db()
