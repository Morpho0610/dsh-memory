"""用 MCP 客户端 SDK 自测 stdio 服务：列工具 + 写 + 召回。"""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data", "mcp_test.db")


async def main() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = DB + suffix
        if os.path.exists(p):
            os.remove(p)
    params = StdioServerParameters(
        command=os.path.join(HERE, ".venv", "bin", "python"),
        args=[os.path.join(HERE, "mcp_server.py")],
        env={**os.environ, "MEMORY_DB_PATH": DB, "HF_ENDPOINT": "https://hf-mirror.com"},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])

            r = await session.call_tool(
                "memory_write",
                {"text": "测试框架偏好 unittest", "subject": "测试框架", "predicate": "preferred", "project": "demo"},
            )
            print("write A:", r.content[0].text)
            r = await session.call_tool(
                "memory_write",
                {"text": "测试框架改用 pytest", "subject": "测试框架", "predicate": "preferred", "project": "demo"},
            )
            print("write B:", r.content[0].text)

            r = await session.call_tool("memory_recall", {"query": "测试框架用哪个", "top_k": 3, "project": "demo"})
            rows = json.loads(r.content[0].text)
            print("recall:", [x["content"] for x in rows])
            assert any("pytest" in x["content"] for x in rows)
            assert not any("unittest" in x["content"] for x in rows)

            # 另一个工作区必须查不到
            r = await session.call_tool(
                "memory_recall", {"query": "测试框架用哪个", "project": "other-ws"}
            )
            assert json.loads(r.content[0].text) == [], "cross-project leak!"
            # 不传 project 必须报错（不允许全局记忆）
            try:
                await session.call_tool("memory_write", {"text": "没有工作区的记忆"})
                raise AssertionError("memory_write without project should fail")
            except Exception:
                pass
            # scope=all 能跨工作区查
            r = await session.call_tool(
                "memory_write", {"text": "另一个工作区的事实", "project": "ws-b"}
            )
            r = await session.call_tool(
                "memory_recall", {"query": "另一个工作区", "scope": "all"}
            )
            assert any("ws-b" == x["project"] for x in json.loads(r.content[0].text))

            r = await session.call_tool("memory_stats", {})
            print("stats:", r.content[0].text)
    print("MCP self-test PASS")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
