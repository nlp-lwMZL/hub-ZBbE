# modes/cli —— 命令行即工具（子进程 + 白名单）

**一句话定位**：只给模型一个工具 `run_cli(command)`，让它自己拼命令行；我们起子进程执行，并用白名单挡住危险命令。

**怎么跑**

```powershell
python main.py "茅台最近一个月涨了还是跌了？给出首尾收盘价。" --mode cli
python main.py "茅台最近一个月涨了还是跌了？" --mode cli --mock

# 命令行工具本体可以脱离 Agent 单独用（先证明工具真能返回数据）
python modes/cli/toolcli.py quote --symbol 600519
python modes/cli/toolcli.py kline --symbol 600519 --start 2026-01-05 --end 2026-03-31
```

**这一层 122 行，做三件事**

1. `shlex.split()` 把命令拆成参数列表，**不交给 shell**（`shell=False`）；
2. 子命令白名单：`quote / kline / news / profile / fx / announcements`，不在表里的一律拒绝；
3. 45 秒超时，并按 `error_type=empty|exec_error|timeout` 还原失败类型。

**为什么刻意关掉管道**：`a | b` 是 CLI 最强的组合力，但 `|` 一开，`>`、`&&`、`$(...)` 就都跟着进来，
白名单只能管住第一个词。多步组合交给循环（两次调用），换来「模型写不出我说不清的命令」。

**产物**：终端轨迹；批量评测见 `eval/run_stage_eval.py --mode cli`。
**注意**：工具跑在子进程里，父进程的模块级状态传不过去 —— 失败注入靠环境变量传递（见 `tools/mock_store.py`）。
