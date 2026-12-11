# code — 状态机驱动的计算器 Agent（DeepSeek 决策）

一个**小到能一口气读完**的 Agent 示例：运行主循环是一台有限状态机（FSM），
决策交给 DeepSeek 的 tool calling（用 openai 官方 SDK 调用），能力来自工具注册表里注册的计算器。

- **状态机管流程**：非法流转直接抛 `InvalidTransition`，不会乱序/卡死
- **DeepSeek 管决策**：模型只负责「调哪个工具、传什么参数、怎么回答」
- **计算器管执行**：`ast` 白名单求值，没有 `eval`，注入表达式一律拒绝
- **官方 SDK 调用**：`OpenAI(...).chat.completions.create(...)`，不再手写 HTTP
- 只依赖 `openai` 一个第三方包（`urllib` 那套已经换掉）
- 没有 API Key 时自动回退到规则策略，离线也能跑
- 75 个单元测试，全部不联网（注入假客户端）

## 快速开始

```bash
cd code

# 只有一个第三方依赖：openai 官方 SDK
pip install -r requirements.txt

# Windows
set DEEPSEEK_API_KEY=sk-xxxxxxxx
# bash / zsh: export DEEPSEEK_API_KEY=sk-xxxxxxxx

python main.py                # 有 Key 用 DeepSeek，没有就回退规则策略
python main.py --demo         # 内置演示（会真实调用 5 次模型）
python main.py --policy rules # 强制离线规则策略
python main.py --quiet        # 只看答案，不打印迁移轨迹
python main.py --diagram      # 打印 Mermaid 状态图
```

```
你 > 帮我算一下 (12+8)*3/4 等于多少
  [idle] --START--> [thinking]
  (thinking) 调用工具 calculator({'expression': '(12+8)*3/4'})
  [thinking] --TOOL_CALL--> [acting]
  (acting) 观察：calculator -> {'expression': '(12+8)*3/4', 'value': 15.0, 'display': '15'}
  [acting] --TOOL_RESULT--> [observing]
  [observing] --OBSERVED--> [thinking]
  (thinking) 直接回答：(12+8)*3/4 = 15
  [thinking] --FINAL--> [answering]
  [answering] --ANSWERED--> [done]
答 > (12+8)*3/4 = 15
   状态轨迹：idle -> thinking -> acting -> observing -> thinking -> answering -> done
```

当库用（`src` 布局，先把 `src/` 放进 `PYTHONPATH`）：

```bash
set PYTHONPATH=src        # bash / zsh: export PYTHONPATH=src
python your_script.py
```

```python
import os
from calculator import Agent, OpenAIConfig, OpenAIPolicy, build_default_registry

registry = build_default_registry()
config = OpenAIConfig(api_key=os.environ["DEEPSEEK_API_KEY"])   # 默认 deepseek-flash
agent = Agent(registry, OpenAIPolicy(config, registry))

result = agent.run("2的10次方是多少")
print(result.answer)            # 2**10 = 1024
print(result.transition_path()) # ['idle', 'thinking', 'acting', 'observing', 'thinking', 'answering', 'done']
```

## 目录结构

标准的 src 布局：包放在 `src/calculator/` 下，`main.py` 和测试会自动把 `src/` 加进
`sys.path`，所以不装包、不设 `PYTHONPATH` 也能直接跑。

```
code/
├── src/
│   └── calculator/
│       ├── state_machine.py   # 通用有限状态机：迁移表 + 合法性校验 + 轨迹
│       ├── tools.py           # Tool / ToolRegistry / 安全计算器
│       ├── agent.py           # Agent 主循环（状态机驱动）+ 规则策略
│       ├── llm.py             # 大模型策略（openai SDK + tool calling）
│       └── __init__.py
├── tests/                     # 75 个单元测试
├── main.py                    # CLI 入口
├── requirements.txt           # 只有 openai
└── README.md
```

## 状态机

状态与事件都用 `StrEnum` 定义，迁移规则集中在 `agent.py` 的 `TRANSITIONS` 元组里：

| 源状态 | 事件 | 目标状态 | 含义 |
| --- | --- | --- | --- |
| idle | START | thinking | 收到问题 |
| thinking | TOOL_CALL | acting | 决定调用工具 |
| thinking | FINAL | answering | 决定直接回答 |
| acting | TOOL_RESULT | observing | 工具执行完毕 |
| observing | OBSERVED | thinking | 结果进上下文，继续决策 |
| answering | ANSWERED | done | 本轮结束 |
| thinking / acting | FAIL | error | 出错终止 |
| done / error | RESET | idle | 准备下一轮 |

```mermaid
stateDiagram-v2
    IDLE --> THINKING: START
    THINKING --> ACTING: TOOL_CALL
    THINKING --> ANSWERING: FINAL
    THINKING --> ERROR: FAIL
    ACTING --> OBSERVING: TOOL_RESULT
    ACTING --> ERROR: FAIL
    OBSERVING --> THINKING: OBSERVED
    ANSWERING --> DONE: ANSWERED
    DONE --> IDLE: RESET
    ERROR --> IDLE: RESET
```

`observing → thinking` 这条回边让 Agent 支持**多轮工具调用**：模型可以先算 A，
拿到结果后再决定算 B。`max_steps` 兜底，防止模型无限调工具。

## DeepSeek 接入（openai SDK）

`OpenAIPolicy` 只做三件事：拼请求、调 SDK、把响应翻译成 `Decision`。

```python
from openai import OpenAI

client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=config.timeout)

class OpenAIPolicy:
    def decide(self, context: Context) -> Decision:
        params = self._params(context)                     # system + user + 历史工具调用
        completion = self.client.chat.completions.create(**params)
        message = completion.choices[0].message
        if message.tool_calls:
            return Decision(tool_calls=(...))              # 去调计算器
        return Decision.finish(message.content)            # 直接回答
```

几个实现要点：

| 关注点 | 做法 |
| --- | --- |
| 依赖 | 官方 `openai` SDK；`llm.py` 里惰性 import，没装 SDK 也只会报一句可读的错 |
| 工具协议 | `registry.catalog()` 直接就是 `tools` 字段，`calculator` 自带 JSON Schema |
| 多轮历史 | 每条观察重建成 `assistant(tool_calls)` + `tool` 两条消息，`tool_call_id` 一一对应 |
| 并行调用 | 模型一次返回多个 `tool_calls` 时，全部交给同一次 `acting` 执行 |
| 可测试性 | `OpenAIPolicy(..., client=假客户端)` 注入即可，测试不联网、不需要真装 SDK |
| 兼容服务 | 换 `base_url` + `model` 就能接 OpenAI / 通义 / vLLM / Ollama，协议不用改 |
| 错误处理 | 401/403/404/429、超时、连不上都翻译成 `LLMError`，最终落到状态机的 `error` 状态 |

配置项（环境变量或命令行）：

```bash
DEEPSEEK_API_KEY     必填
DEEPSEEK_MODEL       默认 deepseek-flash（也可用 --model deepseek-chat / deepseek-reasoner）
DEEPSEEK_BASE_URL    默认 https://api.deepseek.com
```

失败时长这样：

```
[x] 鉴权失败（401，API Key 无效或已过期）：Authentication Fails, Your api key: ****test is invalid
```

想换成 OpenAI 官方（或别的兼容服务）也很简单：

```bash
set DEEPSEEK_API_KEY=sk-...                       # 这里就填对应服务商的 Key
set DEEPSEEK_BASE_URL=https://api.openai.com/v1
set DEEPSEEK_MODEL=gpt-4o-mini
python main.py
```

DeepSeek 的思考开关用 `--thinking` 打开，会作为 `extra_body` 传给接口：

```bash
python main.py --thinking
```

## 工具注册

工具是「函数 + JSON Schema」，注册后按名字查找：

```python
from calculator.tools import ToolRegistry

registry = ToolRegistry()

@registry.tool(
    name="now",
    description="返回当前时间",
    parameters={"type": "object", "properties": {}},
)
def now() -> str:
    ...
```

计算器本身：

```python
>>> from calculator import calculate
>>> calculate("(12+8)*3/4")
{'expression': '(12+8)*3/4', 'value': 15.0, 'display': '15'}
>>> calculate("1/0")
ToolError: 除数不能为 0
>>> calculate("__import__('os')")
ToolError: 不支持的函数：__import__（可用：abs, max, min, round, sqrt）
```

支持 `+ - * / // % **`、括号、`sqrt/abs/round/min/max`、常量 `pi/e`，
并兼容中文写法（`×`、`÷`、`（ ）`、全角数字）。

## 换成别的策略

`Policy` 是个 Protocol，实现 `decide()` 即可，状态机与工具一行都不用改：

```python
class MyPolicy:
    def decide(self, context):
        ...
        return Decision.act("calculator", expression="1+2")   # 或 Decision.finish("...")
```

## 测试

```bash
python -m unittest discover -s tests -t . -v
```

```
Ran 75 tests ... OK
```

OpenAI 部分全部通过注入假客户端（`client=`）验证，不消耗额度；
错误映射用假的 `openai` 模块测，SDK 有没有装都能跑。
