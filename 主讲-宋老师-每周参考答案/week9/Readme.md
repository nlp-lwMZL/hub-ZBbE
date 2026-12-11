# 课后作业参考答案 · 给 Agent 集成新工具（语种识别 + 计算器）

> **作业要求（复述）**：参考课上项目，自己往 Agent 的工具层里加至少一个新工具。
> 可以从前面课上学过的模型/服务里挑一个接进来，也可以自己写一个小工具（比如计算器）。
>
> **本目录是一个最小的、能独立跑通的 Agent**：主循环 + LLM 客户端 + 工具消息约定 +
> 注册表 + 两个工具 + 离线自检。从课上项目继承的只有 6 个文件加 5 个空 `__init__.py`（第二节），
> 行情/新闻等原有工具、CLI/MCP 接法、service / eval 都没有搬过来。
>
> 两个工具分别是：
> - `detect_language`：把语种识别实战里训练好的字符级 RNN 分类器包成工具；
> - `calculate`：一个不用 `eval()`、按 AST 白名单求值的计算器。

---

## 一、独立运行

```powershell
cd 课后作业/week9
pip install -r requirements.txt

# 不需要 API Key、不联网：25 项检查（工具 15 项 + Agent 循环 10 项）
python offline_selfcheck.py
```

真实问答（需要能访问 `LLM_BASE_URL`，默认 DeepSeek 官方地址）：

```powershell
$env:LLM_API_KEY = "sk-xxxx"

python main.py "先判断这句外文是哪种语言：'El Banco Central elevó las tasas de interés.'；再把置信度乘以 100 保留一位小数。"
python main.py "同上" --json
```

单独调试两个工具：

```powershell
python tools/langid.py "El Banco Central elevó las tasas de interés."
python tools/calculator.py "round(1478.93*300*1.005, 2)"
```

> 本目录只有两个工具，所以问股价、新闻会被告知「没有对应工具」——
> 这是刻意的：最小版不带原来的六个 HTTP 工具，合回完整项目后它们才在（第四节）。

---

## 二、从课上继承了什么（只有 6 个文件）

| 文件 | 处理 | 作用 |
|---|---|---|
| `harness/react.py` | 原样 | ReAct 主循环（本作业的核心继承物） |
| `common/llm_client.py` | 原样 | OpenAI 兼容客户端，Key / BaseURL 全走环境变量 |
| `common/trajectory.py` | 原样 | 轨迹与失败类型的数据结构 |
| `tools/messages.py` | 原样 | 工具消息构造（错误三要素 / 查不到与接口坏分开 / 成功带元信息） |
| `modes/function_call/runner.py` | 原样 | `FunctionCallProvider`，把注册表接到循环上 |
| `main.py` | 精简 | 去掉 CLI/MCP 分支与 `--mock`，只留 Function Call |

**这次新写的**：`tools/langid.py`、`tools/calculator.py`、
`tools/registry.py`（最小版，只注册两个工具）、`offline_selfcheck.py`、
`requirements.txt`、`README.md`，加上语种模型 `models/langid_rnn_v8.pt`（0.7 MB）。

> 另有 5 个空的 `__init__.py`（`common/`、`harness/`、`modes/`、`modes/function_call/`、`tools/`），
> 只用来让这些目录能作为包导入，不含任何逻辑。

没有搬过来的：原有六个行情/新闻工具、`modes/cli`、`modes/mcp`、`service`、`eval`、
`agent_eval`、批量评测与界面。它们不是「作业能单独跑通」的最小集，
合回完整项目的方法见第四节。

---

## 三、目录

```
课后作业/week9/
├── main.py                     # 命令行入口（只跑 Function Call）
├── offline_selfcheck.py        # 不联网自检：直接调工具 + 假模型跑真循环
├── requirements.txt            # openai + torch
├── common/
│   ├── llm_client.py           # 继承：模型客户端
│   └── trajectory.py           # 继承：轨迹结构
├── harness/
│   └── react.py                # 继承：主循环
├── modes/function_call/
│   └── runner.py               # 继承：Provider
├── tools/
│   ├── messages.py             # 继承：工具消息约定
│   ├── registry.py             # 最小注册表（只含两个新工具）
│   ├── langid.py               # 新增：detect_language
│   └── calculator.py           # 新增：calculate
└── models/
    └── langid_rnn_v8.pt        # 语种模型（随作业提供）
```

---

## 四、合回完整课上项目

最小版里 `tools/registry.py` 只有两个工具。合回时**不要覆盖**课堂的 registry，
把下面三段并进去即可；两个工具的 schema 直接照抄本目录 `tools/registry.py` 里的两个 dict。

### A. `tools/registry.py`（3 处）

```python
# ① 顶部
from . import calculator, langid

# ② TOOL_IMPLS 里加两行
TOOL_IMPLS = {
    ...
    "detect_language": langid.detect_language,
    "calculate": calculator.calculate,
}

# ③ TOOL_SPECS 末尾追加两个 dict（照抄本目录同名文件）
```

> 最常见的「接了一半」：只加 `TOOL_SPECS` 不加 `TOOL_IMPLS`，
> 模型会调用，但 `dispatch()` 返回「没有名为 detect_language 的工具」；
> 反过来只加实现不加 schema，模型永远不知道有这个工具。两边必须同时加。

课堂的 `dispatch()` 带离线样例回放：两个新工具没有 fixtures，会直接走本地实现，
不受 `TOOLS_MOCK` 影响，这是正常行为。

### B. CLI（2 处，可选）

CLI 模式只给模型一个 `run_cli(command)`，命令会进子进程，
所以工具在 CLI 里有两个身份：**`toolcli.py` 的子命令** 和 **`runner.py` 的白名单项**。

```python
# modes/cli/toolcli.py：加两个子命令
p = sub.add_parser("lang", help="判断文本语种")
p.add_argument("--text", required=True)

p = sub.add_parser("calc", help="算术计算")
p.add_argument("--expression", required=True)

impl_name = {..., "lang": "detect_language", "calc": "calculate"}[args.command]
```

```python
# modes/cli/runner.py：白名单 + 给模型看的命令说明
ALLOWED_SUBCOMMANDS = {..., "lang", "calc"}
# CLI_TOOL_SPEC 的 description 里补两行：
#   lang --text "<原文>"         判断语种（8 种，含引号）
#   calc --expression "<表达式>" 算术计算（含引号）
```

文本和表达式**必须整体用引号包住**，否则 `shlex.split` 会按空格切成多个参数；
子命令不在白名单里会被直接拒绝（CLI 的安全边界）。

### C. MCP（2 处，可选）

```python
# modes/mcp/server.py：每个工具声明一次，客户端 list_tools 才能发现
@mcp.tool()
def detect_language(text: str) -> str:
    """判断一段文本的语种（ar/en/es/hi/ja/pt/ru/zh 八种）。只判断，不翻译；
    法语、德语等不在列表里的语言会被强行归类，结果要结合置信度看。"""
    return _wrap("detect_language", {"text": text})

@mcp.tool()
def calculate(expression: str) -> str:
    """计算纯算术表达式（+ - * / // % **、括号、abs/round/min/max/sqrt）。
    百分数先写成小数；只算数，不带单位。"""
    return _wrap("calculate", {"expression": expression})
```

```python
# 必须在 mcp.run() 之前、于主线程加载模型
if __name__ == "__main__":
    from tools import langid
    langid.warmup()
    mcp.run()
```

那两行 `warmup()` 不是可选项，原因见第六节第 1 条踩坑。

### 改动量对照

| 接入方式 | 要改的地方 | 新增成本 | 原因 |
|---|---|---|---|
| **Function Call** | `tools/registry.py`：`import` / `TOOL_IMPLS` / `TOOL_SPECS` | 3 处 | schema 和实现都由 registry 统一管 |
| **CLI** | 上面 + `toolcli.py` 子命令 + `runner.py` 白名单与说明 | 再 2 处 | 工具变成「子进程 + 白名单」，必须手写子命令 |
| **MCP** | 上面 + `server.py` 两个 `@mcp.tool` + 启动前预热 | 再 2 处 | 工具在独立进程里声明能力，`list_tools` 才发现得到 |
| **循环** | `harness/react.py` | **0** | 循环逻辑与接入方式无关，这正是课上那条结论 |

一句话：**注册表解决「模型知道有这个工具」，包装层解决「这次调用怎么执行」。**

---

## 五、两个工具的设计要点

### 5.1 `detect_language`：把本地模型包成工具

**返回给模型的样子**（真实输出）：

```text
【语种】es（置信度 0.811）
次选：pt 0.187 | hi 0.001 | 判断依据：36 个字符
来源：本地字符级 RNN 分类器 langid_rnn_v8.pt（CPU 推理，无网络）
只支持 ar/en/es/hi/ja/pt/ru/zh 八种语言：法语、德语等不在表里的语言也会被强行归到最接近的一类，
置信度可能很高，不能当成「它说是 en 就真是英语」。
只判断语种，不翻译；也不代表文本内容真实。
```

三个设计点：

1. **懒加载**。`registry.py` 会 `import` 这个模块，所以模块顶层不能 `import torch`，
   否则整个 Agent 启动都变慢。真正读模型放到第一次调用时。
2. **失败分型**。模型文件缺失、torch 没装、文本太短/没有字母，分别给不同的
   `error_type` 与「下一步怎么办」，不能统一成一句「失败」。
3. **能力边界写进消息**。这是 8 类**闭集**分类器：遇到没训练过的语言，它不会说
   「不知道」，而是强行归到最像的一类——实测德语短句被认成 `en`，置信度 0.98。
   不把这件事告诉模型，它就会拿一个错答案继续往下算。

顺带一个教学点：工具背后可以是 HTTP 接口，也可以是本地模型，
**工具层只认 schema 和返回结构**。

### 5.2 `calculate`：确定性交给解释器，安全边界交给自己

模型心算 `1480*300*1.005` 经常错，而且错得很像对的。这类问题不该让它猜。

**为什么不用 `eval()`**：

```python
eval("__import__('os').system('del ...')")   # 模型生成的参数是不可信输入
```

工具是进程内直接执行的，用 `eval` 等于把整台机器交给模型。
本实现用 `ast.parse` + 节点白名单，只放行：

- 数字常量、`+ - * / // % **`、一元正负号、括号；
- `abs / round / min / max / sqrt` 五个函数；
- 其余（变量名、属性、比较、字符串、关键字参数）一律拒绝。

再加三道量级防护：表达式长度 ≤ 200 字符、乘方指数 ≤ 1000、整数结果 ≤ 256 位。
`9**9**9` 会在外层指数处被拦下，不会把进程算死。

**浮点尾差怎么展示**：`1480*300*1.005` 的真实值是 `446219.99999999994`。
结果行显示 `= 446220`（12 位有效数字），下面单独一行 `浮点精确值：446219.99999999994`。
这样模型写回答时抄干净的那个数，需要严格值的时候也拿得到。

**消息里明确「只算数、不带单位」**：模型很容易把「300 股 × 1480 元」直接说成
「总成本 446220」，漏掉佣金、单位。工具消息把这件事写清楚，比在系统提示里说十遍管用。

---

## 六、踩坑记录（学生最可能撞上的）

| # | 现象 | 根因 | 解法 |
|---|---|---|---|
| 1 | MCP 模式第一次调 `detect_language` **永久卡住**：没输出、不报错、不超时 | MCP 的同步工具跑在 anyio 工作线程里，**首次 import torch / 加载模型在这个线程里会阻塞**（CPU 模型也会）；普通子线程不会 | 在 `mcp.run()` 之前于主线程 `langid.warmup()`，工具里只做推理 |
| 2 | 模型从不调用新工具 | `description` 只写了「判断语种」，没写「什么时候用」 | 把触发场景写进描述：用户用非中文提问、拿到外文原文时用 |
| 3 | 调用报「参数不匹配」 | schema 把 `expression` 写成 `number` / 传了数组 | 表达式一律 `string`，描述里给一个正确示例 |
| 4 | 一次工具异常，整条 Agent 循环崩掉 | 工具内部没有兜底 | 所有异常转成 `{ok: False, error_type, content}`；`dispatch()` 还有一层兜底 |
| 5 | 计算器报参数错误 | 写成 `5%`、`300股*1480元`、带中文单位 | 只传纯算术式：`0.05`、`300*1480`；参数错误消息里给出正确写法 |
| 6 | 结果是一长串 `446219.99999999994` | 二进制浮点固有误差 | 结果行取 12 位有效数字，另给「浮点精确值」行；要定长就 `round(x, n)` |
| 7 | 只加 schema 或只加 impl | 注册表两边是分开的 | `TOOL_SPECS` 与 `TOOL_IMPLS` 同时加 |
| 8 | `detect_language` 报模型文件不存在 | 模型没放到 `models/` | 放到项目 `models/langid_rnn_v8.pt`，或用 `LANGID_MODEL` 指定 |
| 9 | CLI 模式工具「存在但一调就被拒」 | 子命令没加进 `ALLOWED_SUBCOMMANDS` | toolcli 子命令、白名单、命令说明三处同步改 |
| 10 | 第一次调用要好几秒 | 懒加载 torch + 读 checkpoint（本机实测 2–15 秒，视机器与杀软扫描） | 正常；之后单次 < 30 ms。MCP 已在启动时预热 |

---

## 七、验证结果

### 7.1 离线自检：25 项全过（本目录可复现）

- **A 部分（15 项）**：语种 es/ja/zh、过短文本、无字母文本、乘法+百分比、
  `round()`、除零、`__import__` 注入、指数爆炸、变量名、工具数量与 schema 类型；
- **B 部分（10 项）**：单工具语种、单工具计算、多步（先判语种 → 按观察里的置信度再算），
  检查步数、工具序列、每步 `ok`、参数是否来自上一步观察。

### 7.2 真实模型（本目录可复现，Function Call）

同一道「先判语种、再把置信度乘 100」：2 步、0 失败，
`detect_language` → `calculate("round(0.811*100, 1)")`，答案 81.1。

### 7.3 并入完整项目后（按第四节 A–C）

两个工具在 CLI / MCP 下也各跑通一轮：均 2 步、0 失败，
MCP 的 `list_tools` 自动发现 8 个工具（原 6 + 新 2）。
真实回答由模型组织，措辞每次会变；工具结果是确定的。

一个要提前说明的副作用：完整项目的工具清单从 6 个变成 8 个，课上那套 32 条回归题的
分数可能晃 1–3 题（候选工具变多，偶发选错的机会变大）。这不是接错了，是基线变了——
复量时应当拿同一把尺子重新记基线，而不是拿旧分直接对比。

---

## 八、交作业前的自检清单

- [ ] 工具名用动词开头（`detect_language` / `calculate`），和已有工具风格一致
- [ ] `description` 写了「什么时候用」和「边界在哪」，不是只写「这是什么」
- [ ] 参数类型、`required`、示例都对，模型照着能填对
- [ ] 成功消息带来源；涉及数字的带单位或说明（本工具无时间，写清「本地」）
- [ ] 失败返回 `ok=False` + `error_type` + 「下一步怎么办」
- [ ] 工具内部 `try/except`，不把异常抛回循环
- [ ] `python offline_selfcheck.py` 通过；接回完整项目后 Function Call 能跑
- [ ] 留下证据：`--json` 轨迹或前端截图

---

## 九、还可以怎么扩展

- 接前面的**文本分类 / 事件抽取**模型：输出从「一段话」变成结构化字段，更适合当工具；
- 给计算器加 `unit_convert`（万元/亿元、百分比）——注意它和 `calculate` 的职责要分开；
- 为两个新工具录 `fixtures.json`，让 CLI / MCP 在断网时也能回放；
- 把语种判断用在真实链路上：外文公告先判断语种，再决定是否走翻译/摘要分支。

---

## 附：评分参考（可按班级情况调整）

| 维度 | 建议分值 | 看什么 |
|---|---|---|
| 能跑通 | 30 | 离线自检通过；真实问答能选中并正确调用新工具 |
| 工具设计 | 25 | schema 描述、参数类型、返回值元信息、能力边界 |
| 失败处理 | 20 | 参数错误/异常/空结果都有结构化返回，循环不中断 |
| 集成深度 | 15 | 只说 Function Call 给基础分；合回完整项目后 CLI / MCP 也打通给满 |
| 说明与证据 | 10 | README 说清改了什么、为什么；附轨迹或截图 |
