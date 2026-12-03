# dsh-memory 插件

DSH 记忆层插件（configuration-only bundle），把本机 `dsh-memory` 记忆引擎的
MCP stdio 服务挂进 Harness。

- 引擎与数据：`/opt/dsh-memory`（README 见该目录）
- 接入方式：`@deepseek-ai/dsh-mcp-client`（stdio）
- 工具前缀：`mcp__memory__*`

安装：在 DSH 里对本目录执行安装（Plugins → 添加插件，或 plugin_manager install_bundle）。
