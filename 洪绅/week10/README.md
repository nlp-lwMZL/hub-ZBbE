# Week 10 · 从提问到工具调用的 Agent Loop

这个 Agent 可以查本地资料、联网搜索和计算。演示时重点观察模型如何选择工具，以及工具结果如何影响下一次模型调用。

## 快速启动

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

远程服务请使用供应商提供的密钥、API 根地址和模型名。根地址不包含 `/chat/completions`。修改后重启服务。

联网搜索使用 DeepSeek Search。模型地址为 `https://api.deepseek.com` 或其 `/v1` 路径时可复用模型密钥。其他模型服务需要另填 `DEEPSEEK_API_KEY`。修改配置后重启程序。

## Web 对话工作台

后端使用 FastAPI，页面使用 React、TypeScript 和 Ant Design X。使用 Node.js 22.12 或更高的 22.x 版本，在项目根目录运行以下命令。

```bash
npm --prefix web ci
npm --prefix web run build
uv run uvicorn agent.api:app --host 127.0.0.1 --port 8000
```

打开 [Agent Lab](http://127.0.0.1:8000)。本地服务没有用户认证，请仅监听回环地址。开发时可在另一个终端运行 `npm --prefix web run dev`，用 Vite 打印的地址访问，WebSocket 会转发到 8000 端口。

- DeepSeek 可设置 `LLM_BASE_URL=https://api.deepseek.com` 和 `LLM_MODEL=deepseek-flash`，并在本机填写 `LLM_API_KEY`。当前适配对官方地址使用非思考模式，以支持标准工具消息回传。
- 配置好 .env 后重启后端即可自由提问。模型密钥只在 Python 进程中使用。内置 Bash 默认关闭，启用后每条命令都要在网页中确认，60 秒未确认自动拒绝。
- 点击回答上方的运行摘要可回看对应轮次。展开模型步骤查看发送的消息和响应，展开工具步骤查看调用 ID、参数和结果。右侧还会显示各步骤计时和总耗时。工具结果按注册表的长度限制截断，页面与模型看到相同的内容。
- 同一页面可新建、切换、删除对话。每个连接一次处理一个请求，刷新或重启后可继续已保存的对话，运行步骤只在当前页面保留。停止运行会取消后续步骤，不会撤销已经完成的动作。

[FastAPI 服务](agent/api.py) 通过 `/api/chat` WebSocket 接收 ask、stop、delete 和 approve 事件。[Agent Loop](agent/loop.py) 按顺序发送 model、response、tool、result 事件。[前端会话](web/src/session.ts) 将每对事件合并为一个步骤，由[运行时间线](web/src/Trace.tsx) 展示。模型响应按调用完成时返回，未逐字流式输出。

在侧栏「记忆与配置」查看或删除长期记忆。问答和长期记忆保存在本机 `.agent-data/memory.sqlite3`。每次提问会带入当前对话最近 10 轮问答及跨对话的长期记忆。可在 `.env` 中设置 `ENABLE_BASH=true`，重启服务后演示命令授权。

以下示例可以直接粘贴到网页输入框。建议每个示例新建一个对话。

## 1. Agent Loop 如何串起多个工具

> 先查本地资料，找到青禾工坊每组人数和收费规则，再用计算器算出 4 组满员合办一场的总费用。列出算式并引用文件名。

在 [run_agent](agent/loop.py) 中，模型每次都会收到对话消息和可用工具定义。下面是一条预期执行路径，具体调用顺序由模型决定。

1. 模型请求 `rag_search`，程序执行检索，把带有 `tool_call_id` 的结果追加到消息列表。
2. 模型读到人数与收费规则后请求 `calculator`，程序把计算结果再次写入消息列表。
3. 模型返回正文且没有新的工具请求，循环结束。预期总费用为 **4 × 6 × 37 + 95 = 983 元**，场地费只计一次。

在运行摘要中核对调用 ID，确认每个请求都能找到对应结果。一次模型响应可以请求多个工具。默认最多调用模型 8 次，包含生成最终回答的那一次。

## 2. 工具调用如何执行

> 请调用 calculator 计算 (128 + 37) * 6，并告诉我结果。

展开计算器步骤，查看参数 `{"expression":"(128 + 37) * 6"}` 和返回值 `990`。[工具注册入口](agent/runtime.py) 声明工具名称、用途和参数。[注册表](agent/tools/registry.py) 解析 JSON，校验参数并调用[计算器](agent/tools/calculator.py)。如果参数有误，程序会把错误返回给模型，供下一轮修正。

## 3. 联网搜索如何核对来源

> 请用 web_search 搜索 Python 官网最近发布的稳定版，给出版本号、发布日期和官网链接。排除预发布版，证据不足时说明缺少什么。

展开 [web_search](agent/tools/search.py) 的结果，检查标题、链接和摘要是否支持回答。工具最多返回 5 条去重结果，只提供搜索摘要。打开引用的发布页可以进一步核对日期和版本。

## 4. RAG 如何根据本地资料回答

> 只查本地资料，青禾工坊的夜间编程体验课在哪间教室？请引用原文和文件名。

1. **切分**　[检索模块](agent/retrieval/index.py) 每段最多 500 个字符，相邻片段重叠 80 个字符，保留文件名、PDF 页码和字符偏移。
2. **向量化**　[Embedding 模块](agent/retrieval/embedding.py) 用 ONNX Runtime 在本机运行 [BGE-small-zh-v1.5 量化模型](https://huggingface.co/Xenova/bge-small-zh-v1.5)。首次使用需联网下载约 24 MB 的模型与分词器到 Hugging Face 缓存，之后可离线检索。每个片段生成一个归一化的 512 维向量。
3. **建库与检索**　FAISS 的 `IndexFlatIP` 保存片段向量。问题加上检索提示后由同一模型编码。对单位向量计算内积即可得到余弦相似度，按分数返回最多 3 个正分片段。命中只代表内容相近，回答时仍需核对原文。
4. **生成答案**　`rag_search` 将这些片段交回模型，由模型组织回答并标注来源。

**验证持久化**　首次调用 `rag_search` 时生成 `.agent-data/rag/docs/index.faiss` 和 `chunks.json`。后者含原文、来源、文档哈希和模型版本，请勿分享缓存目录。重启服务后再次检索会加载磁盘索引，只对问题做向量化。新增、删除、重命名或修改资料后，下次检索会重建整个索引。模型版本或切分参数改变也会重建。可删除该缓存目录来手动重建。

示例资料 [workshop.md](docs/workshop.md) 是虚构的。预期能看到来源 `[workshop.md@0]` 和教室 **松石楼 B307**。把教室改成 B308，新建对话后再问一次，观察工具返回的原文和答案是否随之更新。

可在 `docs/` 下添加 UTF-8 文本、Markdown、CSV 或带文本层的 PDF。问题和检索结果会发给配置的模型服务，联网查询还会发给搜索服务。请使用非敏感资料。
