"""SQLite 单文件存储：主表 + FTS5 虚表 + sqlite-vec vec0 虚表。

全部数据（原文 / 分词 / 向量）都在同一个 .db 文件里。
"""
import sqlite3
from pathlib import Path

import sqlite_vec

EMBED_DIM = 768  # BAAI/bge-base-zh-v1.5

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    content     TEXT NOT NULL,
    embedding   BLOB,                       -- float32 向量（与 vec0 双写，便于备份/迁移）
    subject     TEXT,                       -- 冲突检测：主题（如 "python测试框架"）
    predicate   TEXT,                       -- 冲突检测：谓词（如 "preferred"）
    topic_key   TEXT,                       -- subject || '|' || predicate
    valid_from  TEXT NOT NULL,
    valid_to    TEXT,                       -- NULL = 当前有效
    created_at  TEXT NOT NULL,
    source      TEXT,
    meta        TEXT,
    project     TEXT                        -- 所属工作区；NULL = 全局
);

CREATE INDEX IF NOT EXISTS idx_memories_topic
    ON memories(topic_key) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS idx_memories_valid
    ON memories(valid_to);

-- FTS5：content_seg 存 jieba 分词后的文本；原文留在 memories.content
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    memory_id UNINDEXED,
    content_seg,
    tokenize='unicode61 remove_diacritics 2'
);

-- sqlite-vec：768 维向量
CREATE VIRTUAL TABLE IF NOT EXISTS memory_vec USING vec0(
    memory_id TEXT PRIMARY KEY,
    embedding FLOAT[768]
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """打开（并按需初始化）数据库。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA busy_timeout=5000")
    con.executescript(SCHEMA)
    _migrate(con)
    return con


def _migrate(con: sqlite3.Connection) -> None:
    """给存量库补列（幂等）。"""
    cols = {r["name"] for r in con.execute("PRAGMA table_info(memories)")}
    if "project" not in cols:
        con.execute("ALTER TABLE memories ADD COLUMN project TEXT")
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_project "
        "ON memories(project) WHERE valid_to IS NULL"
    )
    # 库级兜底：禁止无工作区的记忆（应用层已校验，这里再拦一层）
    con.execute(
        """
        CREATE TRIGGER IF NOT EXISTS memories_project_required
        BEFORE INSERT ON memories
        WHEN NEW.project IS NULL OR NEW.project = ''
        BEGIN
            SELECT RAISE(ABORT, 'project is required: memories belong to a workspace');
        END
        """
    )
    # 旧 topic_key 形如 "subject|predicate"，补成 "<project>||subject|predicate"
    con.execute(
        "UPDATE memories SET topic_key = '||' || topic_key "
        "WHERE topic_key IS NOT NULL AND instr(topic_key, '||') = 0"
    )


def serialize(vec) -> bytes:
    return sqlite_vec.serialize_float32(vec)
