# 本地代码库与开发助手（ReAct Agent）

一个命令行 REPL 演示：同一段 ReAct 主循环同时接入三种工具来源——进程内 Function Calling、白名单 CLI、官方 MCP filesystem server。启动时会打印工具清单与示例问题；每次提问逐步打印轨迹，最后给出答案与统计。

## 环境准备

```bash
conda activate py312-tc
python -m pip install -r requirements.txt
```

MCP 使用 `npx @modelcontextprotocol/server-filesystem` 启动 filesystem server，因此还需要本机有可用的 `npx`（Node.js）。作业根目录会被授权给该 server。

## 配置大模型

```bash
export LLM_API_KEY='你的 API Key'          # 或 export DEEPSEEK_API_KEY='...'
export LLM_BASE_URL='https://api.deepseek.com'  # 可选
export LLM_MODEL='deepseek-v4-flash'       # 可选
```

`LLM_API_KEY` 与 `DEEPSEEK_API_KEY` 二选一；`LLM_BASE_URL`、`LLM_MODEL` 有默认值。未配置 Key 时入口不会打印 traceback，也不会启动 MCP，而是给出上述环境变量的配置指引。

## 初始化 sandbox_repo

`sandbox_repo` 是 CLI 演示用的 git 沙盒。首次使用（或目录里没有 `.git` 时）执行：

```bash
python tools/init_sandbox.py
```

脚本会在 `sandbox_repo/` 内生成 5 次有内容的提交；CLI 工具只在固定沙盒目录里执行命令。

## 运行

```bash
python main.py
```

输入自然语言问题后回车；输入 `exit` 或 `quit` 退出，EOF（Ctrl-D）或 Ctrl-C 也会优雅退出。每个问题都会新建三个 Provider（Function Calling / CLI / MCP），MCP 的 server 生命周期只在本次问答内存在。

### 示例问题

- 现在几点？
- 环境变量 LLM_MODEL 是什么？
- 用 `git log --oneline -5` 总结 sandbox_repo 最近的提交。
- 跨三种来源：查 sandbox_repo 最近一次提交，把结果写入 Markdown 报告，再让 MCP filesystem 读回报告核对。
- 算一下 `(12 + 8) * 3` 是多少？

启动横幅列出三类工具：Function Calling 的 `get_current_time` / `get_env_var` / `save_report_to_markdown` / `calculation`，CLI 的 `run_cli`，以及 MCP filesystem 工具——后者由 `list_tools` 自动发现，横幅只说明来源，具体工具名以 server 返回为准。

### 计算器工具（Function Calling）

`calculation` 是 Function Calling 来源下的本地工具，让模型在需要时实际算一遍，而不是靠心算：

- **工具名**：`calculation`；**参数**：`formula`（字符串，数学表达式，例如 `(12 + 8) * 3`、`round(10 / 3, 2)`）。
- **返回**：把计算结果转成字符串作为观察回填给模型（例如 `60`）；参数缺失或表达式非法时返回失败观察（`error_type=exec_error`），模型可据此改正后重试。
- **实现**：用 Python 表达式求值（`eval`）完成，适合课堂演示的四则运算等简单计算。它具备 Python 表达式的完整能力，**请勿传入不可信来源的表达式**——演示时只让它处理你自己给出的算式。

## 轨迹位置

- 每步 JSONL 轨迹：`outputs/traces/trace_*.jsonl`（相对运行目录，控制台会打印本次文件路径）
- 报告文件：`outputs/reports/*.md`（由 `save_report_to_markdown` 写入）

控制台末尾会打印最终答案以及 `step_count` / `error_count` / `total_ms` / `total_tokens`。

## 手测路径

1. 配置环境变量，运行 `python tools/init_sandbox.py`，再 `python main.py`。
2. 先问「现在几点？」验证 Function Calling；再问「环境变量 LLM_MODEL 是什么？」验证环境读取；再问「算一下 (12 + 8) * 3 是多少？」验证 `calculation` 计算器。
3. 问「用 git log --oneline -5 总结 sandbox_repo 最近的提交」验证 CLI 白名单命令。
4. 问跨三种来源的编排问题：CLI 查历史 → Function Calling 写 Markdown 报告 → MCP filesystem 读回核对。
5. 检查控制台的逐步轨迹与最终统计，并打开 `outputs/traces/` 下对应 JSONL 复盘。
6. 输入 `quit` 确认退出；也可用 Ctrl-D / Ctrl-C 退出。

## 失败路径

- **未配置 API Key**：提问后打印 `LLM_API_KEY` / `DEEPSEEK_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` 指引，不出现 traceback，不启动 MCP。
- **工具调用失败**：如命令不在白名单、路径不存在、MCP 返回 `isError`，失败会作为观察回填给模型，最终答案如实说明；轨迹中记录 `error_type`。
- **MCP server 不可用**：检查 `npx` 是否在 PATH、网络能否拉取 `@modelcontextprotocol/server-filesystem`，以及作业根目录授权是否正确。

## 离线冒烟测试

```bash
python -m pytest tests/test_main.py -q
```

测试只验证入口可导入、横幅文案、无 Key 指引与单次问答接线；不打真实 LLM，也不启动真实 MCP/npx。
