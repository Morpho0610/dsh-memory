"""DSH 记忆层 MCP stdio 服务。

暴露工具：
  memory_write  —— 写入一条记忆（同主题旧记忆自动失效）
  memory_recall —— 混合召回（FTS5 + 向量 + RRF）
  memory_stats  —— 当前库统计

注意：stdout 是 MCP 协议通道，日志一律走 stderr。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from memory import db  # noqa: E402
from memory.embedding import Embedder  # noqa: E402
from memory.pipeline import recall, write_memory  # noqa: E402

DB_PATH = os.environ.get(
    "MEMORY_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "memory.db")
)

mcp = MCPServer("dsh-memory")

_con = None
_emb = None


def _handle():
    global _con, _emb
    if _con is None:
        _con = db.connect(DB_PATH)
        _emb = Embedder()
    return _con, _emb


@mcp.tool()
def memory_write(
    text: str, subject: str = "", predicate: str = "", project: str = ""
) -> str:
    """Store one durable memory for future sessions.

    Store: preferences the user states ("from now on use X"), conventions and naming
    rules, config keys and their values, error codes and their meaning, decisions and
    the reason behind them, environment gotchas and workarounds.
    Skip: transient command output, one-off debugging steps, anything already in git,
    and every secret/token/password.

    Pass subject+predicate when the memory belongs to a topic with a single current
    truth (e.g. subject="test framework", predicate="preferred"); writing a new value
    for the same topic automatically invalidates the old one. Omit them for unrelated
    facts.

    project: required. Every memory belongs to a workspace (pass the workspace
    directory name); there are no global memories.
    """
    if not project.strip():
        raise ValueError(
            "project is required: every memory belongs to a workspace "
            "(pass the workspace directory name)"
        )
    con, emb = _handle()
    res = write_memory(
        con,
        text,
        emb,
        subject=subject or None,
        predicate=predicate or None,
        source="dsh",
        project=project or None,
    )
    return json.dumps(
        {
            "id": res["id"],
            "superseded": [s["content"] for s in res["superseded"]],
            "stored": text,
            "project": project or None,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def memory_recall(
    query: str, project: str = "", top_k: int = 5, scope: str = "project"
) -> str:
    """Recall memories by meaning or exact keyword (error codes, config keys, identifiers).

    Returns currently valid memories only: superseded values are never returned.
    Memories are isolated per workspace: scope="project" (default) returns only the
    given project's memories and requires `project` (the workspace directory name).
    scope="all" searches every workspace explicitly (cross-project lookups only).
    """
    con, emb = _handle()
    if scope == "project" and not project.strip():
        raise ValueError(
            "project is required when scope='project': pass the workspace directory "
            "name, or use scope='all' to search every workspace"
        )
    rows = recall(
        con,
        query,
        emb,
        top_k=max(1, min(top_k, 20)),
        project=project.strip() or None,
        scope=scope,
    )
    return json.dumps(
        [
            {
                "content": r["content"],
                "project": r.get("project"),
                "rrf": round(r["rrf"], 5),
                "fts_rank": r["fts_rank"],
                "vec_rank": r["vec_rank"],
                "created_at": r["created_at"],
            }
            for r in rows
        ],
        ensure_ascii=False,
    )


@mcp.tool()
def memory_stats() -> str:
    """Show how many memories are stored, how many are still valid, and the database path."""
    con, _ = _handle()
    total = con.execute("SELECT count(*) FROM memories").fetchone()[0]
    valid = con.execute("SELECT count(*) FROM memories WHERE valid_to IS NULL").fetchone()[0]
    return json.dumps(
        {
            "db": DB_PATH,
            "total": total,
            "valid": valid,
            "superseded": total - valid,
            "projects": [
                r[0]
                for r in con.execute(
                    "SELECT project FROM memories WHERE project IS NOT NULL "
                    "AND valid_to IS NULL GROUP BY project ORDER BY project"
                )
            ],
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run()
