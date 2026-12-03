# dsh-memory：SQLite + FTS5 + 向量混合记忆层

跨会话持久记忆：关键词精确召回 + 语义召回 + 偏好变更自动失效。
全部本地运行，单文件 SQLite，CPU 推理，无外部服务、无云 API。

## 一键跑通（Ubuntu 22.04 / 24.04，无 GPU）

```bash
sudo apt update && sudo apt install -y python3-venv curl
cd "/opt/dsh-memory"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python demo.py
```

- 首次运行会下载 ONNX 模型（389MB）到 `.model-cache/`，之后离线可用。
- `HF_ENDPOINT` 是给国内网络用的镜像；能直连 HuggingFace 时可不设。
- 不需要 CUDA / torch。

## 技术栈

| 组件 | 选型 |
|---|---|
| 存储 | 单个 SQLite 文件 `data/memory.db`（WAL） |
| 全文索引 | SQLite FTS5 + jieba 预分词（`cut_for_search`） |
| 向量索引 | `sqlite-vec` 的 `vec0` 虚表，768 维 |
| 嵌入 | `BAAI/bge-base-zh-v1.5`，fastembed + ONNX Runtime，CPU |
| 融合 | RRF（倒数排名融合），k=60 |

模型说明：fastembed 官方白名单没有 `bge-base-zh-v1.5`，这里用 `add_custom_model`
挂 `Xenova/bge-base-zh-v1.5` 的 ONNX 转换（与 BAAI 原权重同源），`CLS` 池化 + 归一化。

## 结构

```
dsh-memory/
├── memory/
│   ├── db.py         # schema：memories / memories_fts / memory_vec，WAL
│   ├── textseg.py    # 中英混合分词（标识符整段保留 + jieba）
│   ├── embedding.py  # fastembed 封装（bge-base-zh-v1.5, 768 维）
│   ├── store.py      # 写入原语 + FTS5/vec0 单路检索
│   └── pipeline.py   # write_memory（含冲突失效）+ recall（RRF 融合）
├── demo.py           # 完整 demo + 验收指标
├── step{1..4}_check.py
├── requirements.txt
└── data/memory.db    # 运行时生成，单文件
```

## Schema

```sql
CREATE TABLE memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,          -- 原文
    embedding BLOB,                 -- float32 向量（与 vec0 双写）
    subject TEXT,                   -- 冲突检测：主题
    predicate TEXT,                 -- 冲突检测：谓词
    topic_key TEXT,                 -- subject|predicate
    valid_from TEXT NOT NULL,
    valid_to TEXT,                  -- NULL = 当前有效
    created_at TEXT NOT NULL,
    source TEXT, meta TEXT,
    project TEXT);                  -- 所属工作区（必填，不允许 NULL）

CREATE VIRTUAL TABLE memories_fts USING fts5(
    memory_id UNINDEXED, content_seg,
    tokenize='unicode61 remove_diacritics 2');

CREATE VIRTUAL TABLE memory_vec USING vec0(
    memory_id TEXT PRIMARY KEY, embedding FLOAT[768]);
```

## API

```python
from memory import db
from memory.embedding import Embedder
from memory.pipeline import write_memory, recall

con = db.connect("data/memory.db")
emb = Embedder()

write_memory(con, "测试框架改用 pytest", emb,
             subject="测试框架", predicate="preferred",
             project="my-workspace")          # 必填，无全局记忆

hits = recall(con, "测试框架用哪个", emb, top_k=5,
              project="my-workspace")         # 默认 scope="project"
```

- **写入**：生成向量 → 同 `topic_key` 且 `valid_to IS NULL` 的旧记录置为失效 → 分词写 FTS5 → 写 vec0 + 主表。全程一个 `BEGIN IMMEDIATE` 事务。
- **冲突判据**：`topic_key = <project>||<subject>|<predicate>` 相同即视为同一主题的更新；不做语义比对，确定性优先。主题按项目隔离——A 项目改偏好不会顶掉 B 项目的同名主题。同一主题但不冲突的事实用不同 `predicate` 区分。
- **作用域**：每条记忆都必须属于一个工作区（`project` 必填，空值直接报错）。检索 `scope="project"`（默认，需传 project）只返回该工作区；`scope="all"` 才跨工作区查。
- **召回**：FTS5（`valid_to IS NULL`）+ vec0 KNN（过采样 4 倍后过滤 `valid_to IS NULL`），RRF `score = Σ 1/(60+rank)`。

## 实测（4 核 8G，无 GPU）

| 指标 | 实测 | 目标 |
|---|---|---|
| `recall` p50 | 42.5 ms | — |
| `recall` p95 | 76.2 ms | < 200 ms |
| 单条嵌入 | ~28–35 ms | — |
| 进程 RSS（峰值） | 750 MB | < 2 GB |
| 建库 + 载模型 | ~1.1 s | — |
| 库文件（6 条记忆） | 3.1 MB | — |

库文件偏大是 `vec0` 按 chunk 预分配（默认 1024 行 × 768 维 × 4B ≈ 3MB），属正常。

## 更新代码后要重启

改 `mcp_server.py` 或 `memory/*.py` 后，正在跑的 MCP 实例不会自动加载新代码
（mcp-manager 只在配置变化时重建实例）。重启方式：`kill <mcp_server.py 的 pid>`
让客户端重连，或重启 dsh。

## 已知限制

- 嵌入截断 512 token，超长记忆会被截断（记忆条目建议保持短句）。
- 冲突检测只按 `project + subject + predicate` 判同，语义矛盾需调用方正确标注主题。
- 旧库升级会自动加 `project` 列并把 `topic_key` 补成 `<project>||...`（幂等）。
- 单进程写入；多进程共享需注意写锁（已开 WAL + busy_timeout=5000）。
- DSH 插件接入（MCP stdio 服务）尚未实现。
