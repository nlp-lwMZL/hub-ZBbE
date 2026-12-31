# modes/mcp —— 跨进程协议（stdio JSON-RPC + 自动发现）

**一句话定位**：把同一套工具包成一个 MCP server 声明出去，客户端连上后 `list_tools` **自动发现**能力 —— 工具不再写进 prompt。

**怎么跑**

```powershell
python main.py "五家 2024 年的研发投入占营收比例分别是多少" --mode mcp
python main.py "国睿科技与四创电子之间有没有披露过直接关联交易" --mode mcp

# 单独起 server（由客户端拉起进程是更常见的用法，这里只用于排查）
python modes/mcp/server.py
```

**两个文件的分工**

- `server.py`：用 `FastMCP` 把工具声明成 `@mcp.tool()`；返回值统一由 `_wrap()` 序列化成
  `{"ok", "error_type", "content"}` —— **MCP 通道默认只传文本**，不这样包装，失败态就丢了。
  工具描述直接取自 `tools/registry.py`，保证和 Function Call 给模型看到的是同一份文案。
- `runner.py`：`stdio_client` 拉起 server → `initialize()` → `list_tools()` → 把 MCP 的 `inputSchema`
  转成 OpenAI 的 `tools` 格式（两边本来就是同一套 JSON Schema），然后交给同一个 `run_agent`。

**必须显式传 `env=dict(os.environ)`**：`stdio_client` 默认只给子进程一个过滤后的安全子集，
`PRETRAIN_ROOT`、`TOKENIZER_PATH` 这类变量都不在里面 —— 不传的话，server 进程找不到模型目录，
检索工具直接报错，而父进程看起来一切正常。

**为什么这里没有 `recall_result`**：被外置的工具原文存在 Agent 所在进程的内存里，MCP 服务是另一个进程，
拿不到那份内存，所以取回工具只在 `modes/function_call` 下提供。

**代价**：多一层进程/协议与序列化；协议与 SDK 版本差异要盯着。检索工具在 server 进程里只加载一次索引，
这一点比 CLI 模式（每次调用都是新进程）省。

**产物**：终端轨迹。
