# dsh-memory

给 DeepSeek Harness 的跨会话持久记忆层：**关键词精确召回 + 语义召回 + 偏好变更自动失效**。

全部本地运行，单文件 SQLite，CPU 推理，不依赖任何外部服务或云 API。

```
FTS5(jieba 分词)  ─┐
                   ├─ RRF(k=60) ─→ top_k
sqlite-vec(768维) ─┘
```

## 特性

- **混合召回**：FTS5 处理错误码/配置项/标识符的精确命中，`sqlite-vec` 处理语义相近，RRF 融合两路排名
- **偏好失效**：同一工作区同一主题写入新值时，旧记录 `valid_to` 置位，检索只返回新值
- **工作区隔离**：每条记忆必须属于一个工作区（`project` 必填），不存在全局记忆；A 项目改偏好不影响 B 项目
- **单文件存储**：原文、分词索引、向量全在一个 `memory.db` 里（WAL）
- **CPU 嵌入**：`BAAI/bge-base-zh-v1.5`（768 维），fastembed + ONNX Runtime，无需 torch/GPU
- **实测**：`recall` p95 47.8ms，进程 RSS 750MB（4 核 8G 无 GPU）

## 目录

```
plugin/           # DSH bundle（configuration-only，挂 MCP stdio 服务）
engine/           # Python 记忆引擎 + MCP 服务
  memory/         # schema / 分词 / 嵌入 / 存储 / 召回
  mcp_server.py   # MCP stdio 服务（memory_write / memory_recall / memory_stats）
  demo.py         # 可运行 demo + 验收自检
```

## 安装

引擎与服务装在 `/opt`（DSH 级常驻服务，不要放 workspace），插件 bundle 同样放 `/opt`。

### 1. 引擎

```bash
sudo apt update && sudo apt install -y python3-venv
sudo mkdir -p /opt/dsh-memory && sudo cp -r engine/. /opt/dsh-memory/
cd /opt/dsh-memory
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python demo.py   # 自检，首次会下载 389MB 模型
```

能直连 HuggingFace 时可不设 `HF_ENDPOINT`。模型缓存在 `.model-cache/`，之后离线可用。

### 2. 插件

```bash
sudo mkdir -p /opt/dsh-plugins && sudo cp -r plugin /opt/dsh-plugins/dsh-memory
```

然后二选一：

- DSH Web/Desktop：**Plugins → Add plugin**，选 `/opt/dsh-plugins/dsh-memory`
- 或由 agent 调用 `plugin_manager install_bundle`，`target` 指向该绝对路径

插件把 `mcp-manager.config.servers.memory` 指向 `/opt/dsh-memory`，装好后新会话出现
`mcp__memory__memory_write` / `memory_recall` / `memory_stats`。

> 路径不同的话，改 `plugin/cordis.patch.yml` 里的 `command / args / cwd / env` 即可。

## 用法

模型会自动调用，也可以直接说「记一下：这个项目用 pytest」「上次那个 ERR_5003 是什么」。

```python
from memory import db
from memory.embedding import Embedder
from memory.pipeline import write_memory, recall

con = db.connect("data/memory.db")
emb = Embedder()

write_memory(con, "测试框架改用 pytest", emb,
             subject="测试框架", predicate="preferred",
             project="my-workspace")          # project 必填，无全局记忆

hits = recall(con, "测试框架用哪个", emb, top_k=5, project="my-workspace")
```

- 检索 `scope="project"`（默认）只看该工作区；`scope="all"` 才跨工作区
- 主题键 `topic_key = <project>||<subject>|<predicate>`，同键写入会让旧值失效

## 记什么

工具描述里写死了默认规则：记偏好、约定、配置项、错误码、决策与原因、踩过的坑；
不记临时输出、一次性调试、git 里已有的东西和任何密钥。项目特有的补充写在该工作区
`AGENTS.md` 的「记忆策略」段。

## 已知限制

- 嵌入截断 512 token，超长内容会被截断
- 冲突判定是按 `project + subject + predicate`，不做语义矛盾检测，调用方要正确标注主题
- `project` 目前由模型传（MCP 服务看不到会话工作区），漏传会报错而不是静默落库

## License

MIT
