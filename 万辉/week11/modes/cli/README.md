# modes/cli —— 命令行即工具（子进程 + 白名单）

**一句话定位**：只给模型一个工具 `run_cli(command)`，让它自己拼命令行；我们起子进程执行，并用白名单挡住不在清单里的命令。

**怎么跑**

```powershell
python main.py "萤石网络的间接控股股东是谁" --mode cli
python main.py "太极股份 2024 年报的管理层讨论讲了什么" --mode cli

# 命令行工具本体可以脱离 Agent 单独用（先证明工具真能返回数据）
python modes/cli/toolcli.py query-graph --op chain --company 萤石网络
python modes/cli/toolcli.py read-section --company 太极股份 --year 2024 --section 管理层讨论
python modes/cli/toolcli.py search-report --query 研发投入占营业收入比例 --company 海康威视 --year 2024
```

**这一层做三件事**

1. `shlex.split()` 把命令拆成参数列表，**不交给 shell**（`shell=False`）；
2. 子命令白名单：`search-report / query-graph / read-section / memory-search / memory-write / session-search`，不在表里的一律拒绝；
3. 240 秒超时，并按 `error_type=empty|exec_error|timeout` 还原失败类型。

**为什么刻意关掉管道**：`a | b` 是 CLI 最强的组合力，但 `|` 一开，`>`、`&&`、`$(...)` 就都跟着进来，
白名单只能管住第一个词。多步组合交给循环（两次调用），换来「模型写不出我说不清的命令」。

**要知道的代价**：子进程每次都是全新的。`search-report` 要在新进程里重新加载 embedding 模型与索引，
单次可能要几十秒到一分多钟；`query-graph` 与 `read-section` 读的是本地文件，很快。
这是「工具放在别的进程里」固有的开销，正好可以和 Function Call 的进程内调用（索引只加载一次）做对比。

**为什么这里没有 `recall-result`**：被外置的工具原文存在 Agent 所在进程的内存里，子进程拿不到，
所以取回工具只在 `modes/function_call` 下提供。

**产物**：终端轨迹。
