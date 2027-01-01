# Python CLI Agent 教学示例

使用 Python 3.12 和 uv。在项目根目录执行以下命令。

```bash
uv sync
cp -n .env.example .env
```

在 `.env` 中填写同一服务的三项配置。可以使用任何支持 OpenAI 兼容 Chat Completions 和工具调用的服务。以下是无鉴权本地服务的示例，请替换为实际地址和模型名。

```dotenv
LLM_API_KEY=local
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_MODEL=your-model-id
```

远程服务请使用供应商提供的密钥、API 根地址和模型名。根地址不包含 `/chat/completions`。修改后重新启动 CLI。

仅当三个新变量都不存在时，才读取旧配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`AGENT_MODEL`。新旧配置不会混用。每次提问主代理最多调用模型 MAX_ROUNDS 次，默认 8 次，包含最终回答。

DeepSeek 可设置 `LLM_BASE_URL=https://api.deepseek.com` 和 `LLM_MODEL=deepseek-flash`，并在本机填写 `LLM_API_KEY`。当前适配对官方地址使用非思考模式，以支持标准工具消息回传。

## 命令行交互

运行 `uv run python -m agent` 进入会话。可以按顺序输入下面几行，观察第二个问题怎样使用第一次的计算结果。

```text
计算 3 * 4
把刚才的结果乘以 5
/history
/clear
/exit
```

每次提问开始一轮对话。日志按执行顺序显示模型调用序号、发送的消息数量、可用工具数量、工具名称、调用 ID、参数、执行结果和最终回答。同一个调用 ID 对应一组工具请求和结果。工具结果写回上下文后，模型会再次收到这些消息。

[交互入口](agent/cli.py) 在内存中保留完整的成功轮次，包括工具调用和结果。`/history` 查看历史消息，`/clear` 清空历史，`/exit` 或 Ctrl+D 退出。退出后不保留 CLI 会话。长期记忆由 Agent 自动提取，使用 `/memories` 查看，`/forget 1` 按编号删除。失败轮次不会加入历史，已执行的命令不会撤销。历史随会话增长，接近模型上下文上限时可用 `/clear` 开始新话题。工具参数和输出会显示在终端，请注意共享屏幕时的隐私。

## 单次运行与测试

```bash
uv run python -m agent "查本地资料，列出课程安排和出处。"
uv run python -m agent "联网搜索 Python 官网的最新发布信息，给出链接。"
uv run pytest -q
```

## 子代理

在终端中可直接要求主代理分派任务。简单问题默认由主代理处理，是否调用工具由模型决定。可以试试这条指令。

```text
请一次调用 subagent，让两个子代理分别用计算器算出 128 × 36 和 96 × 49，再比较两项结果并给出差值。
```

主代理通过 [subagent](agent/tools/subagent.py) 传入 `{"tasks":["计算 128 * 36","计算 96 * 49"]}`。同一批任务并行执行，各自使用当前模型和独立消息列表。主代理按输入顺序收到每项最多 2500 字符的答复或失败提示，再汇总给用户。示例的两项结果为 4608 和 4704，相差 96。

- 每次提问最多分派 3 个子任务，每个子代理最多调用模型 `min(MAX_ROUNDS, 4)` 次。调用次数另计，默认上限合计为 8 + 3 × 4 = 20 次，可能增加费用。
- 子代理仅接收子任务说明和专用系统提示，不自动继承会话历史或长期记忆。它只能使用计算器、本地检索和联网搜索，无法调用 Bash、MCP、保存记忆或继续分派任务。
- 终端日志用「子代理 1」等编号区分各任务。按 Ctrl+C 退出程序也会取消运行中的子任务。

## 本地资料、联网与记忆

- 在项目根目录创建 `docs/`，放入 UTF-8 文本（.txt、.md、.markdown、.csv）或带文本层的 PDF。可以按主题分子目录。首次调用 `rag_search` 时解析，文件增删或修改后下次检索自动重建。扫描件请先做 OCR。原始资料和本机记忆目录均已加入 .gitignore。
- `web_search` 调用 [DeepSeek Search](https://api-docs.deepseek.com/zh-cn/guides/search/)。当模型地址为 `https://api.deepseek.com` 或其 `/v1` 路径时默认复用模型密钥。其他服务请单独设置 `DEEPSEEK_API_KEY`，设置后优先使用该密钥。修改 .env 后重启 CLI。缺少搜索密钥时仍可使用其他工具。
- Agent 主动调用 `save_memory` 从当前用户消息中摘录稳定偏好和长期约定，成功回答后写入 `.agent-data/memory.sqlite3`。长期记忆以明文保存，最多 20 条，每条最多 300 字。同一项目目录下的交互式和单次运行共享这些记忆，每次提问都会发送给模型。请避免输入敏感信息。

## 阅读顺序

1. [入口](agent/__main__.py) 读取[配置](agent/config.py)，组装工具和 MCP 会话。
2. [循环](agent/loop.py) 把消息历史和工具定义交给[模型](agent/model.py)。模型返回文本时结束，返回工具请求时依次执行，按调用 ID 写回结果，继续请求模型。
3. [注册表](agent/tools/registry.py) 负责生成工具定义、校验 JSON 参数、限制返回长度和反馈执行错误。新增单参数工具时，实现接收字符串并返回字符串的异步函数，在 [build_registry](agent/runtime.py) 里用 add_text 注册。多参数工具使用 add 传入 JSON Schema。
4. [计算器](agent/tools/calculator.py) 用 AST 解释受限算术表达式。[搜索](agent/tools/search.py) 用 DeepSeek Search 获取最多五条网页摘要，依赖外网和搜索服务可用性。
5. [RAG](agent/retrieval/index.py) 按需递归读取 docs，PDF 按页解析并标注页码。按字符切分后建立 TF-IDF 索引，模型调用 rag_search 时取相似度最高的三个非零结果，标注文件名和从零开始的字符偏移。适合关键词相近的小型资料库，同义改写可能漏检。

## 可选工具

将 ENABLE_BASH 设为 true 后，可以运行 `uv run python -m agent "请用 bash 执行 pwd"`。每次调用需在交互终端输入 yes。[Bash](agent/tools/bash.py) 限制运行时间和输出量，仍拥有当前用户的文件权限，请先核对命令。

复制示例配置即可启动本地 [MCP 服务](examples/server.py)。

```bash
cp mcp.example.json mcp.json
uv run python -m agent "请调用 mcp_demo_greet 问候小明"
```

[客户端](agent/mcp_client.py) 支持多个 stdio 服务，自动发现工具并命名为 mcp_服务名_工具名。可在 mcpServers 下增加 command、args 和可选 env。服务会在启动时运行，工具可由模型直接调用，只配置可信服务。删除或移走 mcp.json 可关闭接入。

问题和工具结果会发送给配置的模型服务，联网搜索会将查询发给外部搜索服务。请勿放入敏感信息。测试使用模拟模型与搜索结果，真实启动本地 MCP 子进程，无需 API 密钥。
