# 记忆层

给 DeepSeek Harness 一套跨会话持久记忆，数据全部留在本地一个 SQLite 文件里。

## 能力

| 工具 | 作用 |
|---|---|
| `memory_write(text, project, subject?, predicate?)` | 写入一条记忆；`project` 必填（无全局记忆）；同主题旧记忆自动失效 |
| `memory_recall(query, project, top_k?, scope?)` | 混合召回；默认只查传入的工作区 |
| `memory_stats()` | 记忆总数 / 有效数 / 库路径 |

## 召回方式

- **关键词**：FTS5 + jieba 预分词，错误码、配置项、标识符能精确命中；
- **语义**：`sqlite-vec` KNN（`BAAI/bge-base-zh-v1.5`，768 维，CPU 推理）；
- **融合**：RRF（k=60），两路排名一起算分。

## 记什么

工具描述里写死了默认规则：记偏好、约定、配置项、错误码、决策与原因、踩过的坑；
不记临时输出、一次性调试、git 里已有的东西和任何密钥。项目特有的补充写在该工作区的
`AGENTS.md`「记忆策略」段。

## 作用域

`project` 必填（工作区目录名），记忆按工作区隔离：A 项目的记忆 B 项目查不到，
A 改偏好也不会顶掉 B 的同名主题。**没有全局记忆**——每条记忆都必须挂在一个工作区下。

- 写入：`project=<工作区>`，空值直接报错
- 检索：`scope="project"`（默认，仅该工作区）/ `"all"`（跨工作区，显式指定才用）

数据库里还有一层 `memories_project_required` 触发器兜底：绕过应用层直接 INSERT 空 project 也会被拒绝。

## 偏好变更

`subject` + `predicate`（同 project 下）相同视为同一主题的“当前唯一事实”。写入新值时：

```
BEGIN IMMEDIATE
  UPDATE memories SET valid_to = now WHERE topic_key = ? AND valid_to IS NULL
  INSERT ... valid_to = NULL
COMMIT
```

之后 `recall` 只返回新值，旧值留在库里（带 `valid_to`）可追溯，但不再召回。

## 配置

`cordis.patch.yml` 里的 stdio 服务指向本机 venv：

- `command`：`.venv/bin/python`
- `args`：`mcp_server.py`
- `env.MEMORY_DB_PATH`：SQLite 文件路径（单文件）
- `env.HF_ENDPOINT`：模型下载镜像（首次启动用）

改了数据库路径或换模型后重启会话生效。
