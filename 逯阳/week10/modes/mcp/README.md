# modes/mcp —— 跨进程协议（stdio JSON-RPC + 自动发现）

**一句话定位**：把同一套工具包成一个 MCP server 声明出去，客户端连上后 `list_tools` **自动发现**能力 —— 工具不再写进 prompt。

**怎么跑**

```powershell
python main.py "宁德时代最近有什么新闻？顺便说下现价。" --mode mcp
python main.py "宁德时代最近有什么新闻？" --mode mcp --mock

# 单独起 server（由客户端拉起进程是更常见的用法，这里只用于排查）
python modes/mcp/server.py
```

**两个文件的分工**

- `server.py`：用 `FastMCP` 把六个工具声明成 `@mcp.tool()`；返回值统一由 `_wrap()` 序列化成
  `{"ok", "error_type", "content"}` —— **MCP 通道默认只传文本**，不这样包装，失败态就丢了。
- `runner.py`：`stdio_client` 拉起 server → `initialize()` → `list_tools()` → 把 MCP 的 `inputSchema`
  转成 OpenAI 的 `tools` 格式（两边本来就是同一套 JSON Schema），然后交给同一个 `run_agent`。

**必须显式传 `env=dict(os.environ)`**：`stdio_client` 默认只给子进程一个过滤后的安全子集，
`TOOLS_MOCK` 与失败注入都不在里面 —— 不传的话，评测的 L3 会静默失效（实测踩过）。

**代价**：多一层进程/协议与序列化；协议与 SDK 版本差异要盯着。

**产物**：终端轨迹。本包不含 agent 级批量评测（那套题集已随上一讲工具下线）。


---

> **[上一讲材料]** 本文件的示例用的是上一讲那批工具（行情 / 新闻 / 汇率 / 公告），
> 那批工具已从注册表下线，注册表现在只有 `search_report` 与 `query_graph`。
> 所以下面的命令在当前工具集下跑不通，这里保留是为了说明「工具接入方式」这一层怎么设计：
> 它和上一讲交付的版本对应。当前可用的接入方式是 `modes/function_call`。
