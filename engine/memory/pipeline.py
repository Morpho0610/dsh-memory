"""写入管线与混合召回（FTS5 + sqlite-vec + RRF）。"""
import time
from typing import Iterable

from . import store

RRF_K = 60  # 倒数排名融合常数


def write_memory(
    con,
    text: str,
    embedder,
    *,
    subject: str | None = None,
    predicate: str | None = None,
    source: str = "agent",
    meta: dict | None = None,
    project: str | None = None,
) -> dict:
    """写入一条记忆，并在同一主题/谓词上做冲突失效。

    ① 生成向量 ② 把同 topic_key 且 valid_to IS NULL 的旧记忆置为失效
    ③ jieba 分词写 FTS5 ④ 写 vec0 + 主表（valid_to 保持 NULL）
    整个过程在一个事务里，避免并发下出现“两条同时有效”。
    """
    vec = embedder.embed_one(text)
    ts = store.now_iso()
    # 主题按项目隔离：A 项目改偏好不会顶掉 B 项目的同名主题
    topic_key = f"{project or ''}||{subject}|{predicate}" if subject else None
    superseded: list[dict] = []

    con.execute("BEGIN IMMEDIATE")
    try:
        if topic_key:
            rows = con.execute(
                "SELECT id, content FROM memories WHERE topic_key = ? AND valid_to IS NULL",
                (topic_key,),
            ).fetchall()
            superseded = [dict(r) for r in rows]
            if superseded:
                con.execute(
                    "UPDATE memories SET valid_to = ? WHERE topic_key = ? AND valid_to IS NULL",
                    (ts, topic_key),
                )
        mid = store.insert_memory(
            con, text, vec, subject=subject, predicate=predicate,
            source=source, meta=meta, valid_from=ts, project=project,
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise

    return {"id": mid, "superseded": superseded}


def recall(
    con,
    query: str,
    embedder,
    top_k: int = 5,
    *,
    pool: int = 50,
    over_fetch: int = 4,
    timings: dict | None = None,
    project: str | None = None,
    scope: str = "project",
) -> list[dict]:
    """双路召回 + RRF 融合，返回 top_k 片段。

    - FTS5：jielba 分词后 MATCH，只看 valid_to IS NULL
    - 向量：vec0 KNN，过采样后过滤 valid_to IS NULL
    - 融合：score = Σ 1/(k + rank), k=60
    """
    t0 = time.perf_counter()
    qvec = embedder.embed_one(query)
    t1 = time.perf_counter()

    fts_rows = store.fts_search(
        con, query, limit=pool, project=project, scope=scope
    )
    t2 = time.perf_counter()

    vec_rows = store.vec_search(
        con, qvec, limit=pool, over_fetch=over_fetch, project=project, scope=scope
    )
    t3 = time.perf_counter()

    fused: dict[str, dict] = {}
    for rank, row in enumerate(fts_rows, start=1):
        e = fused.setdefault(row["id"], {"id": row["id"], "content": row["content"],
                                         "project": row.get("project"),
                                         "rrf": 0.0, "fts_rank": None, "vec_rank": None,
                                         "created_at": row["created_at"]})
        e["rrf"] += 1.0 / (RRF_K + rank)
        e["fts_rank"] = rank
    for rank, row in enumerate(vec_rows, start=1):
        e = fused.setdefault(row["id"], {"id": row["id"], "content": row["content"],
                                         "project": row.get("project"),
                                         "rrf": 0.0, "fts_rank": None, "vec_rank": None,
                                         "created_at": row["created_at"]})
        e["rrf"] += 1.0 / (RRF_K + rank)
        e["vec_rank"] = rank
        e["distance"] = row.get("distance")

    top = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[:top_k]

    if timings is not None:
        timings.update(
            embed_ms=(t1 - t0) * 1000,
            fts_ms=(t2 - t1) * 1000,
            vec_ms=(t3 - t2) * 1000,
            total_ms=(t3 - t0) * 1000,
            fts_hits=len(fts_rows),
            vec_hits=len(vec_rows),
        )
    return top
