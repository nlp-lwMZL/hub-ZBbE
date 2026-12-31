# modes/function_call —— 进程内函数调用（最短路径）

**一句话定位**：把工具的完整 schema 交给模型，模型返回 `tool_calls`，我们在同一个进程里直接调 Python 函数。

**怎么跑**

```powershell
python main.py "萤石网络2024年的营业收入是多少" --mode function_call
python main.py "萤石网络的间接控股股东是谁"     --mode function_call
```

**这一层只有几十行**，两件事：

| 方法 | 做什么 |
|---|---|
| `openai_tools()` | 返回 `registry.get_python_schema()`——**完整的** OpenAI function-calling schema（`{type, function:{...}}` 外层不能省） |
| `call(name, args)` | 直接把 `registry.dispatch(name, args)` 的结果返回 |

**两个容易踩的点**：

1. **不能用 `registry.get_specs()`**。那是给前端展示用的精简视图（只有 `name/description/params`），
   缺了 `function` 外层，服务端会报 `body.tools.0.function: Field required`。
2. **工具清单每次请求都要带上**。模型只认「这一次请求里的 tools」，
   不在请求里它就当这个工具不存在——所以工具一多就会明显吃上下文。

当前清单里有 7 个工具（知识层 3 个、记忆层 2 个、会话层 1 个、取回 1 个），schema 合计约两千 tokens，
每一次请求都要带上。这也是另外两种接法想解决的问题：CLI 只带一段命令说明，MCP 把清单放在 server 侧。

`recall_result` 只在这种接法下可用：被外置的工具原文存在当前进程的内存里，
CLI 与 MCP 的工具跑在别的进程中，拿不到它。
