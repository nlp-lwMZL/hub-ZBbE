# code — 状态机驱动的 Agent（计算器 + 联网搜索，DeepSeek 决策）

一个**小到能一口气读完**的 Agent 示例：运行主循环是一台有限状态机（FSM），
决策交给 DeepSeek 的 tool calling（用 openai 官方 SDK 调用），能力来自工具注册表里的
计算器和联网搜索。

- **状态机管流程**：非法流转直接抛 `InvalidTransition`，不会乱序/卡死
- **DeepSeek 管决策**：模型只负责「调哪个工具、传什么参数、怎么回答」
- **计算器管执行**：`ast` 白名单求值，没有 `eval`，注入表达式一律拒绝
- **联网搜索管信息**：Bing 搜索的 RSS 结果，用标准库解析成标题/链接/摘要
- **官方 SDK 调用**：`OpenAI(...).chat.completions.create(...)`，不再手写 HTTP
- 只依赖 `openai` 一个第三方包
- **没有规则兜底**：必须配置 API Key；没配置就直接报错退出，不再回退到离线规则策略
- 85 个单元测试，全部不联网（注入假客户端 / 假搜索响应）

## 快速开始

```bash
cd code

# 只有一个第三方依赖：openai 官方 SDK
pip install -r requirements.txt

# Windows
set DEEPSEEK_API_KEY=sk-xxxxxxxx
# bash / zsh: export DEEPSEEK_API_KEY=sk-xxxxxxxx

python main.py                # 有 Key 才能运行；没有 Key 会报错退出
python main.py --demo         # 内置演示（包含一次真实联网搜索）
python main.py --quiet        # 只看答案，不打印迁移轨迹
python main.py --diagram      # 打印 Mermaid 状态图
```

> 联网搜索使用 Bing 的 RSS 接口，**不需要额外的搜索 API Key**，但运行环境必须能访问互联网。
> 搜索失败（超时、断网、接口改版等）会作为一次工具失败交给模型，不会让 Agent 崩溃。

```
你 > 帮我搜索一下 DeepSeek 最近有什么新动态
  [idle] --START--> [thinking]
  (thinking) 调用工具 web_search({'query': 'DeepSeek 最近新动态', 'max_results': 5})
  [thinking] --TOOL_CALL--> [acting]
  (acting) 观察：web_search -> {'query': 'DeepSeek 最近新动态', 'count': 5, 'results': [...]}
  [acting] --TOOL_RESULT--> [observing]
  [observing] --OBSERVED--> [thinking]
  (thinking) 直接回答：DeepSeek 最近……（模型根据结果总结，并附上来源链接）
  [thinking] --FINAL--> [answering]
  [answering] --ANSWERED--> [done]
答 > DeepSeek 最近……（模型根据结果总结，并附上来源链接）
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
agent = Agent(registry, OpenAIPolicy(config, registry))          # 策略必须显式传入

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
│       ├── web_search.py      # 联网搜索工具（Bing RSS）
│       ├── agent.py           # Agent 主循环（状态机驱动）
│       ├── llm.py             # 大模型策略（openai SDK + tool calling）
│       └── __init__.py
├── tests/                     # 85 个单元测试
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
拿到结果后再决定算 B，也可以先搜索再计算。`max_steps` 兜底，防止模型无限调工具。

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
            return Decision(tool_calls=(...))              # 去调计算器或联网搜索
        return Decision.finish(message.content)            # 直接回答
```

系统提示词会告诉模型：涉及计算必须调用 `calculator`，需要最新信息或无法确认的事实时
调用 `web_search`，并基于结果回答。

几个实现要点：

| 关注点 | 做法 |
| --- | --- |
| 依赖 | 官方 `openai` SDK；`llm.py` 里惰性 import，没装 SDK 也只会报一句可读的错 |
| 工具协议 | `registry.catalog()` 直接就是 `tools` 字段，两个工具各自自带 JSON Schema |
| 多轮历史 | 每条观察重建成 `assistant(tool_calls)` + `tool` 两条消息，`tool_call_id` 一一对应 |
| 多轮对话 | Agent 保存最近 10 条问答（5 轮），下一轮提问时会一并带上 |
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

没配置 Key 时长这样（不会再有离线规则兜底）：

```
[x] 没有找到 DeepSeek API Key。请先设置环境变量 DEEPSEEK_API_KEY，或用 --api-key 传入（https://platform.deepseek.com/api_keys）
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

默认注册表里有两个工具：

```python
>>> from calculator import build_default_registry
>>> build_default_registry().names()
['calculator', 'web_search']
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

## 联网搜索

`web_search` 走 Bing 搜索的 RSS 结果页（`https://www.bing.com/search?format=rss&q=...`），
只用标准库 `urllib` + `xml.etree.ElementTree` 解析，不需要额外的搜索服务 Key。

```python
>>> from calculator import web_search
>>> web_search("今天的科技新闻", max_results=3)
{'query': '今天的科技新闻',
 'count': 3,
 'results': [{'title': '...', 'url': 'https://...', 'snippet': '...'}, ...]}
```

- `query`：搜索关键词（必填）
- `max_results`：返回条数，1–10，默认 5；超出范围会被夹到边界
- 返回字段：`query`、`count`、`results`（每项含 `title` / `url` / `snippet`）
- 失败时抛 `ToolError`（空关键词、非法响应、超时、断网等），在 Agent 里会变成
  一条失败的观察结果交给模型，模型可以据此说明搜索失败
- 这是真实联网调用；单元测试通过 mock `urlopen` 的固定 RSS 响应来验证解析逻辑

## 换成别的策略

`Policy` 是个 Protocol，实现 `decide()` 即可，状态机与工具一行都不用改：

```python
class MyPolicy:
    def decide(self, context):
        ...
        return Decision.act("calculator", expression="1+2")   # 或 Decision.finish("...")
```

`Agent(registry, policy)` 必须传入策略；原来的 `RuleBasedPolicy`、`extract_expression`
以及 `--policy rules` 离线规则模式已经删除。

## 测试

```bash
python -m unittest discover -s tests -t . -v
```

```
Ran 85 tests ... OK
```

OpenAI 部分全部通过注入假客户端（`client=`）验证，不消耗额度；
搜索部分通过 mock `urlopen` 验证，不真的联网；错误映射用假的 `openai` 模块测，
SDK 有没有装都能跑。
