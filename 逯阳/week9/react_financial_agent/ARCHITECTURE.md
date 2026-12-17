# ARCHITECTURE.md — ReAct Financial Agent 技术方案

## 1. 项目定位

本项目以 A 股金融分析为场景，落地 **ReAct（Reasoning + Acting）** Agent 范式。

核心教学目标：
- 理解 ReAct 的本质：Thought → Action → Observation 循环，推理与行动交替驱动
- 对比两种工程实现：手写 Prompt 解析 vs Function Calling API
- 体会工具异构性的价值：同一 Agent，同一问题，不同工具组合路径不同

### 方案对比表

| 维度 | 手写 Prompt 解析 | Function Calling API |
|------|----------------|----------------------|
| Thought 可见性 | 完全可见，正则解析 | 默认不展示，但 `reasoning_content` 字段里拿得到 |
| 格式稳定性 | 依赖 Prompt 工程，会漂移 | 原生结构化，格式由协议保证 |
| 代码量（核心逻辑，实测） | 108 行（`_parse_step` 29 + `run` 79） | 74 行 |
| 一轮能调几个工具 | 1 个（prompt 硬性规定） | N 个（同轮并发） |
| 可控性 | 高，可定制停止词和格式 | 低，依赖模型实现 |
| 教学价值 | 高，学生能看见每一步 | 次之，适合生产场景 |

> 代码量那一行早先写的是「~150 行 vs ~80 行」，是估的。实测 `wc -l` 后
> 手写版核心是 108 行、FC 版 74 行，比值 1.46 而不是 1.875 —— 两版差距
> 没有想象中大，真正的差额只是手写版多出的 `_parse_step()` 正则解析。

---

## 2. 整体流水线

```
用户问题
    │
    ▼
┌─────────────────────────────────────────────────────┐
│               ReAct 循环（最多 10 步）               │
│                                                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────────┐   │
│  │  Thought  │──▶│  Action  │──▶│ Observation  │   │
│  │ LLM 推理  │   │ 工具调用  │   │  工具返回结果  │   │
│  └──────────┘   └──────────┘   └──────┬───────┘   │
│       ▲                                │           │
│       └────────────────────────────────┘           │
│                      循环                           │
└─────────────────────────────────────────────────────┘
    │ Final Answer
    ▼
Web UI 展示 / CLI 打印

脚本对应：
  react_manual.py          手写Prompt解析版核心循环
  react_function_calling.py Function Calling版核心循环
  tools.py                 5个工具实现
  llm_client.py            LLM 客户端与模型名（两版共用，懒加载）
  agent.py                 统一入口
  serve.py                 FastAPI服务
  index.html               Web UI
  evaluate.py              两种实现对比评估
```

**模型**：两版都走 DeepSeek（`deepseek-v4-flash`，可用 `AGENT_MODEL` 覆盖）。
模型名只在 `llm_client.py` 定义一次——早先两版各自写死，调试时把一边改成
DeepSeek、忘了改回来，`evaluate.py` 就变成「两个模型对比」，结论失去意义。

**Embedding 用本地模型**：`rag_search` 用 `models/bge-small-zh-v1.5`（512 维）
编码查询，索引由 `src/build_index_bge.py` 生成。早先是用 DashScope
`text-embedding-v3`（1024 维）建的索引，那版必须联网且依赖
`DASHSCOPE_API_KEY`；换成本地模型后可以完全离线，也不再需要任何 embedding key。

---

## 3. 工具集设计

### 3.1 工具一览

| 工具名 | 数据来源 | 核心用途 | 典型参数 |
|--------|---------|---------|---------|
| `company_lookup` | 静态字典 | 公司名→股票代码，防幻觉 | `name="贵州茅台"` |
| `rag_search` | FAISS + 本地 bge-small-zh-v1.5（512维） | 年报语义检索，定性内容 | `query="茅台毛利率"` |
| `financial_indicator` | AkShare `stock_financial_abstract` | 近3年结构化财务指标 | `symbol="600519"` |
| `stock_price` | AkShare `stock_zh_a_hist_em` | 历史股价与区间涨跌幅 | `symbol, start_date, end_date` |
| `calculator` | `ast` 白名单求值（无 `eval`） | 四则运算、百分比、CAGR | `expr="91.96-75.79"` |

### 3.2 工具设计原则

**`company_lookup` 是必要的第一步**：没有它，Agent 会把"贵州茅台"直接传入股价接口报错。设计成显式工具后，Thought 里会出现"先查代码"的推理，循环更自然。

**`rag_search` 与 `financial_indicator` 的张力**：两者都能返回财务数字，但 RAG 来自 PDF 原文（定性描述更丰富），AkShare 来自结构化数据（跨年对比更可靠）。Agent 自主决策用哪个，体现推理价值。

**`calculator` 防心算漂移**：LLM 做多位小数运算容易出错，强制走工具确保数字准确，同时让计算步骤可见。

### 3.3 RAG 索引说明

- 数据：5家公司（贵州茅台/五粮液/宁德时代/中国平安/海康威视）2021-2023 年报，共 15 份 PDF
- Embedding 模型：**本地** `BAAI/bge-small-zh-v1.5`（512 维，`models/` 目录）
- 索引：FAISS `IndexFlatIP`，10353 条向量，向量 L2 归一化后内积即余弦相似度
- 构建脚本：`src/build_index_bge.py`（一次性，约 54 秒 / CUDA）

> 早先用的是 DashScope `text-embedding-v3`（1024 维），查询时也必须用同一个
> 模型编码，于是 `rag_search` 强依赖 `DASHSCOPE_API_KEY`。改用本地 bge 重建
> 索引后，**整个项目不再需要任何 embedding API**。
>
> 两套向量维度不同不能混用：512 维查询向量搜 1024 维索引会直接报
> `assert d == self.d`。旧的 `vectorstore/faiss_index.bin`（1024 维，41MB）
> 已不再被加载，保留仅为对照。

---

## 4. 两种实现对比

### 4.1 手写 Prompt 解析版（react_manual.py）

**System Prompt 约束格式**：
```
Thought: 分析当前状态...
Action: 工具名称
Action Input: {"参数名": "参数值"}
```

**停止词**：`stop=["Observation:"]`，让模型在调用工具前停止，由 Python 执行工具后再追加 Observation 继续对话。

**解析逻辑**：
```python
_THOUGHT_RE      = re.compile(r"Thought:\s*(.+?)(?=\nAction:|\nFinal Answer:|$)", re.DOTALL)
_ACTION_RE       = re.compile(r"Action:\s*(\w+)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*(\{.+?\})", re.DOTALL)
_FINAL_RE        = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)
```

**优点**：Thought 完全可见，每步透明，适合教学。
**缺点**：模型偶尔输出格式不规范，parse_errors > 0。

### 4.2 Function Calling 版（react_function_calling.py）

**工具注册**：`TOOLS_SCHEMA` 中每个工具提供 JSON Schema，模型原生理解参数结构。

**循环判断**：
```python
if reason == "stop" or not msg.tool_calls:
    # 模型决定直接回答，循环结束
else:
    # 执行 tool_calls，追加 tool 角色消息继续
```

**缺点**：Thought 默认不在 `content` 里（工具轮是空字符串），要看只能读
`message.reasoning_content` —— 那个字段一直都在，只是代码没读。

---

## 5. 实验结果（手写版示例运行）

**问题**：贵州茅台和五粮液2023年的毛利率哪家更高？差多少个百分点？

| 步骤 | Action | 关键 Observation |
|------|--------|-----------------|
| 1 | `company_lookup("贵州茅台")` | 600519 |
| 2 | `company_lookup("五粮液")` | 000858 |
| 3 | `financial_indicator("600519")` | 茅台2023毛利率 91.96% |
| 4 | `financial_indicator("000858")` | 五粮液2023毛利率 75.79% |
| 5 | `calculator("91.96 - 75.79")` | 16.17 |
| Final | — | 茅台高出五粮液16.17个百分点 |

耗时约 67s（qwen-max 时代的实测值）。换成 DeepSeek 后同一问题的耗时见下表。

### 5.1 两版对比（DeepSeek，5 题 × 2 实现）

| 指标 | 手写版 | FC 版 |
|---|---:|---:|
| 平均轮数 | 3.6 | 2.2 |
| 平均工具调用 | 3.6 | 3.4 |
| 平均耗时 | 17.2s | 7.1s |
| 成功率 | 100% | 100% |
| 解析错误 | 0 | 0 |

两次独立运行（同一模型 `deepseek-v4-flash`），方向一致：

| 运行 | 手写版 | FC 版 |
|---|---:|---:|
| 第 1 次 | 12.6s | 8.4s |
| 第 2 次 | 17.2s | 7.1s |

**这张表最值得看的是「轮数 : 调用数」这一列。**

- 手写版 **3.6 : 3.6** —— 两个数恒等，因为它一轮只能调一个工具，多查一次就多一轮。
- FC 版 **2.2 : 3.4** —— 平均每轮 1.55 个工具，说明同轮并发真的发生了。

手写版多出来的 1.4 轮 LLM 往返，就是它慢一倍多的主要原因。**这不是"FC 版代码
写得好"，而是它的协议允许一次响应里放多个 `tool_calls`，而手写版的格式表达不了
这件事。**

> ⚠️ 口径提醒：n=5、单次运行、推理模型的输出本身有波动。这个表只能说明
> 「这一轮 FC 更快」，不足以支撑「FC 一定更快」的普遍结论。单题看差异最大的是
> Q1（36.2s vs 7.8s），原因是手写版在那题连续检索了 4 次才收敛；而第一次运行
> 里 FC 在 Q3 反而检索了 7 次。**波动的主要来源是模型选择工具的策略，
> 不是实现方式。**

---

## 6. 消融方向建议

| 实验 | 操作 | 观察点 |
|------|------|--------|
| 去掉 `company_lookup` | 直接传公司名给 AkShare | Agent 会报错，观察错误恢复能力 |
| 去掉 `stop=["Observation:"]` | 让模型自己编造 Observation | 幻觉对比，教学价值高 |
| 换 `deepseek-chat`（非推理模型） | 修改 `AGENT_MODEL` 环境变量 | 实测 `reasoning_content` 字段**根本不存在**（`model_extra` 为空、无 `reasoning_tokens`），两版 Thought 都只剩 `content` 里那份；FC 版 `thought` 恒为空，不是 bug |
| 换回 Qwen | 同时改 `LLM_BASE_URL` 和 `AGENT_MODEL` | 观察 `reasoning_content` 与 FC 支持差异，以及 parse_errors 是否增加 |

---

## 7. 关键工程决策与踩坑

| 问题 | 根因 | 解法 |
|------|------|------|
| FAISS search 报 `assert d == self.d` | 旧索引用 DashScope text-embedding-v3（1024维），本地 bge-small 是 512 维 | 用 `build_index_bge.py` 重建 512 维索引（`faiss_index_bge.bin`），查询与建库统一用 bge，彻底去掉 embedding API 依赖 |
| `akshare.stock_a_lg_indicator` 不存在 | AkShare 1.10+ 改名或移除了该接口 | 改用 `stock_financial_abstract`，字段更丰富，响应更快 |
| `akshare.stock_zh_a_hist` 不存在 | AkShare 1.20.46 改名为 `stock_zh_a_hist_em`，参数与返回列不变 | `getattr` 兼容新旧两个名字，老版本自动回退 |
| `stock_price` 报「push2 服务器断开」 | 东财对高频请求做 IP 限流，首次约 5 分钟恢复 | 不是代码问题。期间不要重试，会延长限流；工具会把这句话原样返回给模型 |
| Windows OpenMP 冲突 | torch 与 numpy 各自链接 libiomp5md.dll | 所有脚本顶部加 `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` |
| Thought 为空字符串 | 模型在第2步后有时不输出 Thought，直接输出 Action | 正则解析容忍 Thought 缺失，不影响循环继续 |
| 没有 key 时 import 就崩 | 客户端在模块顶层创建，`OpenAI(api_key=None)` 立即抛异常，工具里的 try/except 一次都执行不到 | 客户端改为懒加载（`llm_client.get_client()` / `tools._get_embed_client()`），缺 key 只在调用时降级 |
| 手写版 0 次工具调用却给出答案 | 模型一次输出多个 Action + Final Answer，`_parse_step` 先查 `Final Answer` 一命中就返回，前面 Action 被丢弃 | 判断顺序改为**先查 Action 后查 Final Answer**；顺带发现这类静默幻觉比报错更危险 |
| `parse_errors` 恒为 0 | `react_manual` yield 的是 `type="error"`，`evaluate.py` 判的是 `"unparseable"`（那是 `_parse_step` 内部值，从未 yield 出去） | 统一判 `"error"` |
| `calculator` 的 eval「沙箱」可逃逸 | `{"__builtins__": {}}` 只挡名字，挡不住字面量出发的属性遍历：`().__class__.__bases__[0].__subclasses__()` 可达，能摸到 `os.system` | 改用 `ast` 白名单求值，`ast.Attribute` 直接判非法 |
| SSE 流莫名结束，前端看不到错误 | `run_in_executor` 的 Future 被丢弃，工作线程异常无人接收；且 `asyncio.Queue.put_nowait` 被跨线程调用（非线程安全） | 保留 Future 并 await；投递改走 `loop.call_soon_threadsafe`；异常转成 `{"type":"error"}` 事件推给前端 |

---

## 8. 目录结构

```
react_financial_agent/
├── src/
│   ├── tools.py                  # 5个工具实现（rag/financial/stock/calc/lookup）
│   ├── llm_client.py             # LLM 客户端与模型名，两版共用（懒加载）
│   ├── react_manual.py           # 手写Prompt解析版 ReAct
│   ├── react_function_calling.py # Function Calling版 ReAct
│   ├── agent.py                  # 统一入口，--mode manual/fc 切换
│   ├── evaluate.py               # 两种实现对比评估
│   └── serve.py                  # FastAPI HTTP服务
├── vectorstore/
│   ├── faiss_index_bge.bin       # 当前使用：512维，10353条，20.2MB（本地 bge 建）
│   ├── faiss_index.bin           # 旧版对照：1024维，~41MB（DashScope 建，代码不再引用）
│   └── faiss_meta.json           # 向量对应的chunk元数据（~15MB）
├── index.html                    # Web UI，流式展示每步循环
├── requirements.txt
├── ARCHITECTURE.md               # 本文件
├── USAGE_GUIDE.md
└── RESUME_GUIDE.md
```
