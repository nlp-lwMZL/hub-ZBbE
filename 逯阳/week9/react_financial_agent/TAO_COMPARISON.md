# T/A/O 的获取方式 —— 手写版 vs Function Calling 版

T = Thought，A = Action，O = Observation。

两版**分工完全相同**：模型只产出 T 和 A，从不执行任何函数；O 由代码执行工具后自己构造。  
差别只在**交接格式** —— 手写版用自然语言约定协议（要解析），FC 版用 JSON Schema 定义协议（直接取）。

> **阅读前提**：本文所有「两份 Thought」的说法都指**推理模型**（`deepseek-v4-flash` / `deepseek-reasoner` 这类）。  
> 换成非推理模型（`deepseek-chat`、qwen-max、GPT-4），`reasoning_content` 字段根本不存在，  
> T 只剩 `content` 里那一份。实测见 §1。

---

## 0. 一眼看全

|                | 手写版                                         | FC 版                                |
| -------------- | ------------------------------------------- | ----------------------------------- |
| **T** 来源       | `content` 里 `Thought:` 后面那段，正则切             | `message.reasoning_content`，直接读     |
| **A** 来源       | `content` 里 `Action:` + `Action Input:`，正则切 | `message.tool_calls[].function`，结构化 |
| **A** 一次几个     | 1 个（格式只允许一个）                                | N 个（数组）                             |
| **O** 由谁构造     | 代码，塞进 `role="user"` 消息                      | 代码，塞进 `role="tool"` 消息              |
| **O** 的协议合法性   | 靠约定（模型被告知这是 Observation）                    | 靠协议（`tool_call_id` 强绑定）             |
| 请求带 `tools` 参数 | **不带**                                      | 带 5 个 schema                        |
| 请求带 `stop` 参数  | `["Observation:"]`                          | 无                                   |
| 解析失败的可能        | 有（正则没命中就丢步）                                 | 无（字段必然存在）                           |

---

## 1. Thought 怎么获取

### 手写版：从自由文本里正则切

System Prompt 里规定了格式：

```
Thought: 分析当前状态，决定下一步做什么
Action: 工具名称
Action Input: {"参数名": "参数值"}
```

代码用 4 条正则切：

```python
_THOUGHT_RE      = re.compile(r"Thought:\s*(.+?)(?=\nAction:|\nFinal Answer:|$)", re.DOTALL)
_ACTION_RE       = re.compile(r"Action:\s*(\w+)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*(\{.+?\})", re.DOTALL)
_FINAL_RE        = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)
```

|                                                                    |                 |          |
| ------------------------------------------------------------------ | --------------- | -------- |
| `_THOUGHT_RE` 用了**前向断言** \`(?=\nAction:                            | \nFinal Answer: | $)\`，意思是 |
| 「一直抓到下一个 `Action:` / `Final Answer:` 或文本结尾为止」，否则会把后面的 Action 一起吞掉。 |                 |          |

**前提：`reasoning_content` 是推理模型才有的，不是所有 LLM 都有。**

这个字段是 2024 年 o1 之后才出现的概念。早期的 LLM（GPT-3.5/4、qwen-max、deepseek-chat）  
是「直接吐答案」，模型内部没有可导出的中间思考 —— 这正是手写版要设计 `Thought:` 那套格式的原因：  
**既然模型不会主动给你思考，就只能用 prompt 逼它写进 `content` 里。**

实测三个模型（同一个问题「91.96 减 75.79 等于多少」）：

| 模型                   | `reasoning_content` | `model_extra`           | `reasoning_tokens` |
| -------------------- | ------------------- | ----------------------- | ------------------ |
| `deepseek-v4-flash`  | 存在，157 字            | `['reasoning_content']` | 62                 |
| `deepseek-chat`（非推理） | **不存在**             | **`[]` 空**              | 无此字段               |
| `deepseek-reasoner`  | 存在，73 字             | `['reasoning_content']` | 25                 |

所以「手写版有两份 Thought」只在**推理模型**下成立：

| 位置                          | 内容          | 谁在读                     | 非推理模型下       |
| --------------------------- | ----------- | ----------------------- | ------------ |
| `message.reasoning_content` | 模型真正的独白     | **没人读**（代码只读 `content`） | **根本没有这个字段** |
| `content` 里 `Thought:` 后    | 按格式写给程序看的复述 | 正则解析                    | 唯一的一份        |

实测同一轮里两份都在，内容不同：`reasoning_content` 是「我们需要回答中文…需要先 company_lookup 贵州茅台…每次只能调用一个工具。开始。」，  
`content` 里则是整理过的「需要先获取两家公司的股票代码，随后检索年报中的2023年毛利率数据。」

这也是为什么 `getattr(msg, "reasoning_content", None) or ""` 要写成 `or ""` ——  
换成非推理模型后它恒为空串，FC 版的 `thought` 就永远是空的。**那不是 bug，是模型没这个能力。**

### FC 版：直接读字段

```python
thought = getattr(msg, "reasoning_content", None) or ""
```

`reasoning_content` 是 DeepSeek 的非标准扩展字段，SDK 的 `ChatCompletionMessage` 里没有这个属性，  
落在 `model_extra` 里，所以必须用 `getattr` 而不是 `msg.reasoning_content`。

**这里曾经写错过**：原代码是 `"thought": ""`，注释写「Function Calling 版 Thought 在模型内部，不可见」。  
那是错的 —— 字段一直都在，只是没去读。现已改成上面这行。

实测该字段长度在 0 ~ 2675 字之间波动，**且可能为空**：简单决策（直接决定调哪个工具）时经常没有，  
要算数、要检索时才产生。所以读不到不是 bug，是模型这次没想。

---

## 2. Action 怎么获取

### 手写版：文本 → 正则 → `json.loads`

```python
action_m = _ACTION_RE.search(text)              # 拿到工具名
input_m  = _ACTION_INPUT_RE.search(text)        # 拿到 {"name": "贵州茅台"} 这段
action_input = json.loads(input_m.group(1)) if input_m else {}
```

两个脆弱点：

1. `_ACTION_INPUT_RE` 用 `\{.+?\}` 非贪婪匹配，**参数里有嵌套花括号就会截断**
2. `json.loads` 失败时静默降级成 `{}`，然后工具收到空参数报 `TypeError`

### FC 版：数组直取

```python
for tool_call in msg.tool_calls:
    tool_name = tool_call.function.name
    tool_args = json.loads(tool_call.function.arguments)
```

注意 `arguments` 是 **JSON 字符串**不是对象，仍要 `json.loads` 一次 —— 这是唯一还留着解析的地方，  
但结构由 API 保证，不会因为模型多写一句话就解析失败。

**关键差别：`tool_calls` 是数组。** 一次响应可以带 N 个工具调用，同轮并发。  
手写版做不到 —— 格式约定「每次只能调用一个工具」，正则也只 `search` 第一个。

实测代价（茅台五粮液毛利率那道题）：

|      | 模型写了几个 Action | 实际执行 |         丢弃 |
| ---- | ------------: | ---: | ---------: |
| 手写版  |        **11** |    6 | **5（45%）** |
| FC 版 |             5 |    5 |          0 |

手写版第 1 轮模型就把整条链写完了（2 lookup + 2 rag + 1 calculator + 1 Final Answer），  
解析器只取第一个，剩下 4 个静默丢弃，下一轮模型只能重新想一遍。

---

## 3. Observation 怎么获取

**两版都是代码构造的，模型从不产出 O。** 差别在塞进哪个 role。

### 手写版：伪造一条用户发言

```python
messages.append({"role": "assistant", "content": llm_output})       # 模型说的
messages.append({"role": "user", "content": f"Observation: {observation}\n"})  # 代码假装用户说的
```

这里 `role="user"` 是**假的** —— 用户从没说过这句话，是代码借用 user 身份把工具结果喂回去。  
模型能工作是因为 System Prompt 里约定了「收到工具结果后继续推理」，它把这条 user 消息当成工具结果看。

配合 `stop=["Observation:"]` 使用：让模型在写出 `Observation:` 之前停住，把「执行工具」这一步留给代码。

### FC 版：协议规定的 tool 消息

```python
messages.append(msg)                                    # 带 tool_calls 的 assistant 消息
messages.append({
    "role":         "tool",
    "tool_call_id": tool_call.id,                       # 强绑定到具体那个调用
    "content":      str(observation),
})
```

`role="tool"` 是 OpenAI 协议里专门为此设计的角色，`tool_call_id` 保证「这条结果对应哪个调用」。  
没有伪造身份，也没有 stop token —— 模型看到 `tool_calls` 存在就知道自己该停，API 层面 `finish_reason`  
会返回 `tool_calls` 而不是 `stop`。

**这也是 FC 版不需要 `stop` 参数的原因**：`finish_reason` 本身就是停止信号。

---

## 4. 为什么会有这个差别

一句话：**手写版把协议写在自然语言里，FC 版把协议写进 JSON Schema。**

|        | 手写版                    | FC 版                        |
| ------ | ---------------------- | --------------------------- |
| 协议载体   | System Prompt 里的一段格式说明 | `tools=[...]` 的 JSON Schema |
| 谁来保证格式 | 模型的服从性 + 正则的宽容度        | API 的结构化输出                  |
| 出错表现   | 正则没命中 → 丢步 / 静默幻觉      | 字段必然存在，最多是参数不对              |
| 换模型风险  | 高（换个模型格式就漂）            | 低（只要支持 tool calling）        |

手写版最危险的失败模式不是报错，是**静默幻觉**：模型一次输出 2 个 Action + 1 个 Final Answer，  
`stop` 没触发（它没写 `Observation:`），解析器先命中 `Final Answer` → 两个 Action 丢弃 →  
**0 次工具调用**，输出却写着「数据来源：company_lookup」。

现在已把判断顺序改成「先查 Action、后查 Final Answer」，但同轮多 Action 仍然只执行第一个（见 §2）。

---

## 5. 代码位置

| 内容   | 手写版                                      | FC 版                                      |
| ---- | ---------------------------------------- | ----------------------------------------- |
| 正则定义 | `react_manual.py` L69-72                 | 无                                         |
| 解析函数 | `_parse_step()` L75-111                  | 无                                         |
| T 提取 | `_parse_step()` 里 `thought_m.group(1)`   | `getattr(msg, "reasoning_content", None)` |
| A 提取 | `_parse_step()` 里 `action_m` / `input_m` | `msg.tool_calls[]`                        |
| O 构造 | L186-190                                 | L122-126                                  |
| 停止信号 | `stop=["Observation:"]` L140             | `finish_reason == "tool_calls"`           |

---

## 6. 三个容易混淆的点

1. **「Thought 不可见」是错的 —— 但只在推理模型下成立。** 用 `deepseek-v4-flash` 时两版都能拿到，  
   手写版甚至有两份（`reasoning_content` + `content` 里的复述）。换成 `deepseek-chat` 这种非推理模型，  
   `reasoning_content` 字段直接不存在，两版都只剩 `content` 里那份，FC 版的 `thought` 恒为空。
2. **Observation 不是模型产出的。** 两版都是代码执行工具后构造的消息。手写版伪装成 `user`，  
   FC 版用协议规定的 `tool`。所谓「ReAct 循环」里的 O，本质是代码在驱动。
3. **`arguments` 是字符串不是对象。** FC 版唯一还需要 `json.loads` 的地方，别写成  
   `tool_call.function.arguments["name"]`。
