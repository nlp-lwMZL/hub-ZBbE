# agent_lab · 性能测试投研工作台

个人实验项目：基于性能测试平台数据的生产级 Agent 工作台。场景=标的，批次/归档=报告期，脚本/事务指标=分部数据，Agent=研究员，结论必须带数据出处。

- 设计文档：[agent_lab-生产级架构设计.md](./docs/agent_lab-生产级架构设计.md)
- 原交接文档：[agent_lab-设计与技术选型.md](./docs/agent_lab-设计与技术选型.md)
- 前后端接口约定：[docs/api-contract.md](./docs/api-contract.md)
- 调用关系与最小骨架：[docs/agent_lab-调用关系与最小骨架.md](./docs/agent_lab-调用关系与最小骨架.md)
- RAG 工程流程：[docs/agent_lab-RAG工程流程.md](./docs/agent_lab-RAG工程流程.md)

## 当前状态

已实现单页前端、FastAPI 网页服务（同源静态页 + REST + SSE）、LLM 统一客户端、手写 ReAct 循环、工具目录与网关、三种工具接入模式（本地 Function Call、CLI、MCP），以及记忆系统（Markdown 日志为唯一真相源 + SQLite 派生视图、四道写入闸、跨会话记忆注入与检索、历史会话检索、上下文预算与压缩策略）。会话/运行/事件仍保存在进程内存中，重启清空（跨重启保留的是 `outputs/memory/` 下的记忆条目与消息历史）；持久化、worker、评测与前端联调后续按设计文档接入。

## 记忆与上下文

运行时会在 `outputs/memory/` 下自动生成（目录可用 `AGENT_LAB_MEMORY_DIR` 覆盖）：

- `entries.md`：长期记忆日志，追加式、只写不改，是唯一真相源
- `memory.db`：SQLite 派生视图（会话、消息、记忆条目），可从 `entries.md` 重放重建
- `audit.jsonl`：每条候选记忆过四道闸（来源 → 置信 → 敏感 → 冲突）的审计记录，被拒的也留痕

每次运行会：召回偏好与相关记忆注入 system 块；把本轮消息（含失败时的部分消息）写入会话历史；按 `AGENT_LAB_CONTEXT_BUDGET`（默认 64000）与 `AGENT_LAB_CONTEXT_STRATEGY`（`none` / `window` / `truncate` / `summary` / `externalize`，默认 `none`）组装上下文并按需压缩；`externalize` 在非 `function_call` 模式或未开放 `recall_result` 时自动降级为 `truncate`。记忆预算读 `AGENT_LAB_MEMORY_BUDGET`（默认 800 tokens）。

新增 4 个工具（`function_call` 模式下与原有 5 个只读工具一起开放）：`memory_search`、`memory_write`（唯一非只读）、`session_search`、`recall_result`。

## 联网搜索与技能

- 联网搜索：`web_search`（`function_call` 模式开放），走 DeepSeek Search/Fetch 接口（`POST /v1/tools/search`、`/v1/tools/fetch`），Key 与 LLM 共用 `LLM_API_KEY`（回退 `DEEPSEEK_API_KEY`）。参数 `query`（1～128 字符）、`count`（默认 5，最多 50）、`read_top`（默认 0，最多 3 条抓正文）；按次计费，返回带 `[序号]` 引用编号。可用 `DEEPSEEK_SEARCH_BASE_URL` 覆盖接口地址。
- 技能（渐进式披露）：`src/agent_lab/skills/*/SKILL.md`，索引（名称 + 描述 + 何时用）每轮注入 system，标题里的触发词命中后才把技能正文拼进 system。现有 4 个技能：`ai_news_briefing`（联网 AI 新闻速览）、`batch_compare`（批次脚本性能对比）、`daily_report`（场景最新结果日报）、`bug_scan`（场景 Bug 排查）。环境变量 `AGENT_LAB_SKILLS=0` 关闭索引注入，`AGENT_LAB_SKILLS_BODY=0` 只注入索引不自动展开正文。技能库页签（`/api/skills`）展示每个技能的索引/正文 token 成本。
- 上下文账本固定块为 `system / tools / skills / memory / history`，轨迹页每轮组装都会显示技能索引的 token 占用。

## 工具式子代理（subagent）

- `run_subagent` 是工具清单里的普通工具：`function_call` / `mcp` 模式下由 `providers/subagent.py` 的 `SubagentProvider` 包装进工具清单（`cli` 模式不提供，`AGENT_LAB_SUBAGENT=0` 可关闭）。
- 主代理根据工具描述与系统提示词规则 12 自行决定何时委派：多对象横向对比（多个批次/场景分别查再对比）、需要多轮 `web_search` 的调研、一个提问含多个独立子问题、单个子任务结果很大；多对象/多子问题时按对象拆开，每个对象单独调用一次 `run_subagent`。单批次/单场景的简单查询、一次工具调用能答的问题、需要让用户确认的步骤不派。触发靠模型判断，不是关键词硬匹配。
- 子代理在隔离上下文里跑一轮完整 ReAct：新 `ContextManager`、空历史、不注入主对话的技能/记忆，只开放调用方指定的工具子集（省略 `tools` 时开放除 `run_subagent` / `memory_write` / `recall_result` 外的全部工具，且永远不含 `run_subagent`，禁止递归）；跑完只把最终结论作为工具结果回传主代理。
- 可调环境变量：`AGENT_LAB_SUBAGENT_MAX_STEPS`（默认 5）、`AGENT_LAB_SUBAGENT_BUDGET`（默认 32000）、`AGENT_LAB_SUBAGENT_TIMEOUT_S`（默认 180）。
- 子代理过程以 `subagent_start / subagent_context / subagent_step / subagent_final / subagent_end` 事件进入主事件流（带 `agent_id`、`parent_step`），轨迹页在触发它的 `run_subagent` 步骤下嵌套展示；run 的 `steps` / tokens 统计仍只计主循环，子代理用量见对应 `subagent_end`。

## 启动网页工作台

先确认 `.env` 已配置 `LLM_API_KEY`，再运行：

```bash
python main.py --serve
```

打开 <http://127.0.0.1:8620>（端口读 `AGENT_LAB_PORT`，默认 8620）。也可以用 uvicorn 直接启动：

```bash
PYTHONPATH=src uvicorn agent_lab.service.app:app --host 127.0.0.1 --port 8620
```

页面与接口同源：研究台可创建会话、提交问题并流式查看工具轨迹与答案；轨迹、数据源状态页使用同一套 `/api` 接口。服务端默认用本地 `function_call` 模式取数，可用环境变量 `AGENT_LAB_PROVIDER` 切换为 `cli` 或 `mcp`（MCP 需要 test-mcp 在 8600 运行）。

未配置 `LLM_API_KEY` 时服务仍可启动，数据源页会标出 LLM 不可用；提交问题会在研究台显示配置错误提示。

## 命令行运行

在 `.env` 中配置 `LLM_API_KEY` 后：

- `python main.py "场景 whtest1 最近一批结果怎么样"`：默认 `function_call`，进程内直接调 test-agent（:8586）
- `python main.py "..." --mode cli`：模型只拿到 `run_cli`，由白名单子命令子进程取数
- `python main.py "..." --mode mcp`：需先启动 test-mcp（:8600）
- 加 `--json` 输出完整轨迹

只读工具 CLI 可脱离 Agent 单独验证：

```bash
PYTHONPATH=src python -m agent_lab.tools.toolcli list-latest-scenario-tasks --days 30
```

运行离线测试：`python -m pytest -q`

## 前端

前端是纯静态文件，位于 `src/agent_lab/web/static/`，不依赖 Node 构建；正常使用请直接启动上面的网页服务，由 FastAPI 同源提供页面与 `/api` 接口。页面行为遵循 [docs/api-contract.md](./docs/api-contract.md)。

## 目录速览

- `src/agent_lab/web/static`：单页前端（原生 JS + SSE）
- `src/agent_lab/service`：FastAPI 网页服务（静态页、运行接口、SSE、数据源探测）
- `src/agent_lab/common`：LLM 统一客户端
- `src/agent_lab/harness`：ReAct 主循环与轨迹
- `src/agent_lab/providers`：function_call / cli / mcp Provider、工具式子代理包装与装配
- `src/agent_lab/memory`：长期记忆（md 日志、SQLite 视图、四道闸、召回）
- `src/agent_lab/skills`：技能注册表与 `SKILL.md`（渐进式披露：索引常驻、正文按触发词加载）
- `src/agent_lab/harness/context.py`：上下文预算、五块账本与压缩策略
- `src/agent_lab/tools`：工具目录、网关、本地只读工具实现、记忆/会话/取回/联网搜索工具与工具 CLI
- `main.py`：入口（`--serve` 启动网页服务，或直接传问题跑命令行）
- `tests/`：离线单测（Mock HTTP + 假 LLM）
- `docs/api-contract.md`：前后端接口约定（REST + SSE）
- 后续后端分层（`worker/ db/ eval/`）按设计文档逐步创建
