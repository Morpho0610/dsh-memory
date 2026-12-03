"""Step 5：完整 demo + 验收指标。

跑法：.venv/bin/python demo.py
"""
import glob
import json
import os
import resource
import statistics
import time

from memory import db
from memory.embedding import Embedder
from memory.pipeline import recall, write_memory

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "demo", "demo.db")

MEMORIES = [
    # (内容, subject, predicate)
    ("项目配置错误码为 ERR_5003，重启后恢复正常", "项目配置", "错误码"),
    ("数据库连接池大小配置为 20，超时会重试三次", "数据库", "连接池"),
    ("日志级别配置为 INFO，生产环境输出到 /var/log/app.log", "日志", "级别"),
    ("部署脚本使用 systemd 管理进程，服务名 dsh-memory", "部署", "进程管理"),
    ("测试框架偏好 unittest，团队统一使用", "测试框架", "preferred"),   # 旧偏好 A
    ("测试框架改用 pytest，团队统一使用", "测试框架", "preferred"),      # 新偏好 B（顶掉 A）
]

QUERIES = [
    ("配置错误码 ERR_5003", "项目配置错误码为 ERR_5003，重启后恢复正常"),
    ("启动时报错怎么办", "项目配置错误码为 ERR_5003，重启后恢复正常"),
    ("测试框架用哪个", "测试框架改用 pytest，团队统一使用"),
    ("日志输出到哪", "日志级别配置为 INFO，生产环境输出到 /var/log/app.log"),
]


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


def main() -> int:
    for f in glob.glob(DB_PATH + "*"):
        os.remove(f)

    t0 = time.perf_counter()
    con = db.connect(DB_PATH)
    emb = Embedder()
    emb.embed_one("预热")  # 触发模型加载，计入首启成本
    boot_ms = (time.perf_counter() - t0) * 1000

    print(f"启动（建库 + 载模型）: {boot_ms:.0f} ms")
    print(f"journal_mode: {con.execute('PRAGMA journal_mode').fetchone()[0]}\n")

    print("== 写入 6 条记忆（含一次 A→B 偏好变更）==")
    for text, subj, pred in MEMORIES:
        r = write_memory(con, text, emb, subject=subj, predicate=pred, source="demo", project="demo")
        mark = f"  ↳ 失效 {len(r['superseded'])} 条旧记忆" if r["superseded"] else ""
        print(f"  + {text[:30]}{mark}")

    print("\n== 召回 ==")
    checks = []
    for q, expect in QUERIES:
        timings = {}
        rows = recall(con, q, emb, top_k=3, timings=timings, project="demo")
        top = rows[0]["content"] if rows else ""
        hit = top.startswith(expect[:12])
        checks.append(hit)
        print(f"  Q {q!r}  [{timings['fts_hits']} fts / {timings['vec_hits']} vec / {timings['total_ms']:.0f} ms]")
        for r in rows[:2]:
            print(f"     {r['content']}")
        print(f"     top1 命中预期: {'PASS' if hit else 'FAIL'}")

    print("\n== 偏好变更正确性 ==")
    rows = recall(con, "测试框架用哪个", emb, top_k=5, project="demo")
    texts = [r["content"] for r in rows]
    b_only = any("pytest" in t for t in texts) and not any("unittest" in t for t in texts)
    print(f"  只返回 pytest、不返回 unittest: {'PASS' if b_only else 'FAIL'}")
    old = con.execute(
        "SELECT valid_to FROM memories WHERE content LIKE '%unittest%'"
    ).fetchone()[0]
    print(f"  旧记忆 valid_to 已置位: {'PASS' if old else 'FAIL'} ({old})")
    print(f"  'unittest' 直达查询也不返回旧值: ", end="")
    leak = any("unittest" in r["content"] for r in recall(con, "unittest", emb, top_k=5, project="demo"))
    print("FAIL" if leak else "PASS")

    print("\n== 延迟（30 次端到端，含嵌入）==")
    lat = []
    for i in range(30):
        q = QUERIES[i % len(QUERIES)][0]
        t = time.perf_counter()
        recall(con, q, emb, top_k=5, project="demo")
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    p50, p95 = statistics.median(lat), lat[int(len(lat) * 0.95) - 1]
    print(f"  p50 {p50:.1f} ms | p95 {p95:.1f} ms | max {max(lat):.1f} ms")

    print("\n== 资源 ==")
    rss = rss_mb()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # 把 WAL 合并回主文件
    db_kb = os.path.getsize(DB_PATH) / 1024
    data_dir = os.path.dirname(DB_PATH)
    data_files = sorted(f for f in os.listdir(data_dir) if not f.endswith(("-wal", "-shm")))
    print(f"  RSS {rss:.0f} MB (峰值 {peak:.0f} MB) | 库文件 {db_kb:.0f} KB")
    print(f"  数据目录: {data_dir} -> {data_files}")

    print("\n== 验收 ==")
    results = {
        "recall p95 < 200ms": p95 < 200,
        "RSS < 2GB": peak < 2048,
        "偏好变更只返回 B": b_only,
        "旧记忆不泄漏": not leak,
        "单文件存储": data_files == ["demo.db"],
        "top1 命中": all(checks),
    }
    for k, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    con.close()
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
