"""存储原语：写入一条记忆、FTS5 检索、向量检索。"""
import json
import time
import uuid

from . import db
from .textseg import fts_query, seg_text


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def insert_memory(
    con,
    content: str,
    embedding: list[float],
    *,
    subject: str | None = None,
    predicate: str | None = None,
    source: str = "demo",
    meta: dict | None = None,
    valid_from: str | None = None,
    project: str | None = None,
) -> str:
    """写入一条记忆：主表 + FTS5 + vec0 三处同步。"""
    mid = str(uuid.uuid4())
    ts = valid_from or now_iso()
    topic_key = f"{project or ''}||{subject}|{predicate}" if subject else None

    con.execute(
        """INSERT INTO memories
           (id, content, embedding, subject, predicate, topic_key,
            valid_from, valid_to, created_at, source, meta, project)
           VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)""",
        (mid, content, db.serialize(embedding), subject, predicate, topic_key,
         ts, ts, source, json.dumps(meta or {}, ensure_ascii=False), project),
    )
    con.execute(
        "INSERT INTO memories_fts(memory_id, content_seg) VALUES (?, ?)",
        (mid, seg_text(content)),
    )
    con.execute(
        "INSERT INTO memory_vec(memory_id, embedding) VALUES (?, ?)",
        (mid, db.serialize(embedding)),
    )
    return mid


SCOPES = ("project", "all")


def _scope_clause(scope: str, project: str | None) -> tuple[str, tuple]:
    """按作用域过滤：project 只看本项目，all 跨工作区。不允许全局记忆。"""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if scope == "all":
        return "", ()
    if not project:
        raise ValueError("project is required when scope='project'")
    return " AND m.project = ?", (project,)


def fts_search(
    con,
    query: str,
    limit: int = 20,
    project: str | None = None,
    scope: str = "project",
) -> list[dict]:
    """FTS5 召回（只看当前有效记忆）。"""
    where, params = _scope_clause(scope, project)
    sql = f"""
        SELECT m.id, m.content, m.project, m.created_at, bm25(memories_fts) AS score
        FROM memories_fts f
        JOIN memories m ON m.id = f.memory_id
        WHERE memories_fts MATCH ?
          AND m.valid_to IS NULL{where}
        ORDER BY score
        LIMIT ?
    """
    return [dict(r) for r in con.execute(sql, (fts_query(query), *params, limit))]


def vec_search(
    con,
    embedding: list[float],
    limit: int = 20,
    *,
    over_fetch: int = 1,
    project: str | None = None,
    scope: str = "project",
) -> list[dict]:
    """sqlite-vec KNN 召回（只看当前有效记忆）。

    vec0 先取近邻再过滤 valid_to，所以按 over_fetch 倍过采样，避免失效记忆
    挤占名额导致结果不足。
    """
    k = max(limit * over_fetch, limit)
    where, params = _scope_clause(scope, project)
    sql = f"""
        SELECT m.id, m.content, m.project, m.created_at, v.distance
        FROM memory_vec v
        JOIN memories m ON m.id = v.memory_id
        WHERE v.embedding MATCH ?
          AND v.k = ?
          AND m.valid_to IS NULL{where}
        ORDER BY v.distance
        LIMIT ?
    """
    rows = con.execute(sql, (db.serialize(embedding), k, *params, limit)).fetchall()
    return [dict(r) for r in rows]
