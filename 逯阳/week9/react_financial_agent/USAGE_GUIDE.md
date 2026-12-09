# USAGE_GUIDE.md — 代码调用与测试指南

## 1. 环境准备

### 安装依赖
```bash
pip install -r requirements.txt
# 国内网络慢的话加镜像：
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 配置 API Key
```bash
export DEEPSEEK_API_KEY="sk-xxx"        # 必填，LLM 推理用（两版共用）
export AGENT_MODEL="deepseek-v4-flash"  # 可选，默认就是这个
```

Windows PowerShell：
```powershell
$env:DEEPSEEK_API_KEY = "sk-xxx"
$env:AGENT_MODEL = "deepseek-v4-flash"
```

> **只需要一个 key。** `rag_search` 的向量编码走本地
> `models/bge-small-zh-v1.5`，不联网、不需要 DashScope。
> 早先那版索引是用 DashScope `text-embedding-v3`（1024 维）建的，
> 所以强依赖 `DASHSCOPE_API_KEY`；现在已换成 512 维的本地索引。

### 重建向量索引（一般不需要）
只有换 embedding 模型或换语料时才要重跑，约 54 秒（CUDA）：
```bash
cd react_financial_agent/src
python build_index_bge.py                 # 自动选 cuda，没有就 cpu
python build_index_bge.py --device cpu --batch-size 32
```
产物是 `vectorstore/faiss_index_bge.bin`，`faiss_meta.json` 沿用不重新生成。

---

## 2. 各脚本使用说明

### 2.1 agent.py — 统一命令行入口

```bash
cd react_financial_agent/src

# 手写 Prompt 解析版（默认）
python agent.py --mode manual --question "茅台和五粮液2023年毛利率差多少？"

# Function Calling 版
python agent.py --mode fc --question "宁德时代2023年营业收入是多少？"

# 调整最大步数（默认10）
python agent.py --mode manual --question "..." --max_steps 8
```

**预期输出**（手写版）：
```
============================================================
问题: 茅台和五粮液2023年毛利率差多少？
模型: deepseek-v4-flash  实现: 手写Prompt解析
============================================================

[Step 1]
🧠 Thought: 需要先获取两家公司的股票代码...
🔧 Action:  company_lookup
   Input:   {"name": "贵州茅台"}
👁  Obs:     贵州茅台 的股票代码为 600519
...
✅ Final Answer:
茅台2023年毛利率91.96%，高于五粮液的75.79%，差16.17个百分点。
```

---

### 2.2 react_manual.py — 手写版独立运行

```bash
python react_manual.py
python react_manual.py --question "贵州茅台过去一年股价涨跌幅是多少？"
```

**内部流程**：
1. 构造含工具描述的 System Prompt
2. 调用 LLM，`stop=["Observation:"]` 让模型在工具调用前停止
3. 正则解析 Thought / Action / Action Input
4. 执行工具，获取 Observation
5. 将 Observation 追加到对话历史，继续下一步
6. 检测到 `Final Answer:` 时终止

---

### 2.3 react_function_calling.py — Function Calling 版独立运行

```bash
python react_function_calling.py
python react_function_calling.py --question "海康威视2023年年报的主要风险有哪些？"
```

**与手写版的关键区别**：
- 工具通过 JSON Schema（`TOOLS_SCHEMA`）注册给模型
- 模型通过 `tool_calls` 字段返回工具调用请求，格式由 API 保证
- Thought 过程在模型内部，CLI/UI 中显示为灰色提示

---

### 2.4 evaluate.py — 对比评估

```bash
python evaluate.py
python evaluate.py --output ../evaluation/compare_result.json
```

**评估问题集**（5题）：
- Q1: 跨公司财务对比（茅台 vs 五粮液毛利率）
- Q2: 跨年度趋势 + CAGR 计算（宁德时代营收）
- Q3: 单次年报检索（海康威视风险因素）
- Q4: 股价查询 + 涨跌幅计算（茅台2023全年）
- Q5: 边界拒绝（预测A股走势，应拒绝）

**输出示例**（示意值，不是实测；真跑只需 `DEEPSEEK_API_KEY` + 能连上 akshare）：
```
模型: deepseek-v4-flash（两版共用，差异才能归因到实现方式）
ID   Mode     Steps   Time(s)   Success  ParseErr
──────────────────────────────────────────────────
Q1   manual   5       ...       True     0
Q1   fc       5       ...       True     0
...
```

---

### 2.5 serve.py — Web 服务启动

```bash
cd react_financial_agent/src
uvicorn serve:app --host 0.0.0.0 --port 8000
```

启动后访问：http://localhost:8000

**接口列表**：
- `GET  /health` — 健康检查
- `POST /query/manual` — 手写版，流式 SSE 返回每步
- `POST /query/fc` — Function Calling 版，流式 SSE 返回每步

**SSE 事件格式**：
```json
{"type": "start",  "question": "...", "mode": "manual"}
{"type": "action", "step": 1, "thought": "...", "action": "company_lookup", "action_input": {...}, "observation": "..."}
{"type": "final",  "step": 6, "thought": "...", "answer": "..."}
{"type": "done"}
```

---

## 3. 作为模块调用

```python
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 添加 src 到路径
import sys
sys.path.insert(0, "react_financial_agent/src")

# 手写版
from react_manual import run as manual_run

for step in manual_run("茅台2023年毛利率是多少？", max_steps=10):
    if step["type"] == "action":
        print(f"Step {step['step']}: {step['action']}({step['action_input']})")
        print(f"  => {step['observation'][:100]}")
    elif step["type"] == "final":
        print(f"Final: {step['answer']}")

# Function Calling 版（接口完全一致）
from react_function_calling import run as fc_run
for step in fc_run("宁德时代2023年营收？"):
    ...
```

---

## 4. 工具单独调用

```python
from tools import TOOLS_MAP

# 公司名转代码
print(TOOLS_MAP["company_lookup"](name="贵州茅台"))
# => 贵州茅台 的股票代码为 600519

# 计算器
print(TOOLS_MAP["calculator"](expr="91.96 - 75.79"))
# => 16.17

# 年报检索
print(TOOLS_MAP["rag_search"](query="茅台2023年毛利率", top_k=3))
# => [1] 来源：600519 2023年报 第X页 ...

# 财务指标
print(TOOLS_MAP["financial_indicator"](symbol="600519"))
# => 毛利率: 2025年: 91.18 | 2024年: 91.93 | 2023年: 91.96 ...

# 历史股价
print(TOOLS_MAP["stock_price"](symbol="600519", start_date="20230101", end_date="20231231"))
# => 区间涨跌幅: +2.60%
```

---

## 5. 调试与常见问题

**Q: `rag_search` 报错 `assert d == self.d`**
A: 查询向量和索引维度不一致。`models/bge-small-zh-v1.5` 输出 **512 维**，
必须配 `vectorstore/faiss_index_bge.bin`（512 维）。如果加载的是旧的
`faiss_index.bin`（DashScope 1024 维），就会报这个错。
检查 `tools.py` 里的 `INDEX_PATH` 和 `BGE_MODEL_PATH` 是否配套，
不确定就重跑一次 `python build_index_bge.py`。

**Q: 第一次检索要 20 多秒**
A: 模型加载。sentence-transformers 初始化 bge-small **实测约 28 秒**（184MB 权重 + import torch），
之后每次检索 0.01~0.02 秒。Web 服务在 `lifespan` 里已经预热，启动时多花这 28 秒，
第一个请求就不用等；代价是**端口在预热完成前不监听**，启动后 26 秒内连不上属正常。
CLI 场景下这是每次都付一次的固定开销。

**Q: 还需要 `DASHSCOPE_API_KEY` 吗**
A: 不需要了。早先的索引是用 DashScope `text-embedding-v3` 建的，所以
`rag_search` 强依赖那个 key；现在换成 512 维本地 bge 索引，全项目只依赖
`DEEPSEEK_API_KEY` 一个 key。

**Q: `financial_indicator` 速度很慢（20秒以上）**
A: 正常，AkShare `stock_financial_abstract` 需拉取历史财务数据。第一次调用较慢，Agent 循环中如多次调用同一公司建议加缓存（可选优化）。

**Q: Web UI 显示"请求失败"**
A: 检查 `uvicorn` 是否正常启动，访问 `http://localhost:8000/health` 确认服务状态。

**Q: 手写版 Thought 为空**
A: 分两种情况。①DeepSeek 是推理模型，真正的思考在 `reasoning_content` 字段里，`content` 里那份 `Thought:` 只是按格式复述的摘要——想看完整推理得读 `reasoning_content`。②如果 `content` 里连 `Thought:` 都没有，说明该步模型直接给了 Action，解析器容忍这种情况（thought 置空），不影响工具执行。

**Q: 想换模型**
A: 现在两版都走 DeepSeek，模型名只在 `src/llm_client.py` 定义一次：

```bash
export AGENT_MODEL="deepseek-chat"          # 换模型
export LLM_BASE_URL="https://..."           # 换任何兼容 OpenAI 协议的供应商
```

**不要**在两个 `react_*.py` 里各自改。早先就是这样：手写版写死 qwen-max、
FC 版写死 deepseek-v4-flash，于是 `evaluate.py` 变成了「两个模型对比」，
产出的步骤数和耗时差异根本不能归因到实现方式上。抽 `llm_client.py` 就是为了
防止这种分叉再发生。

**Q: 手写版一次工具都没调，却给出了答案**
A: 已修。根因是模型有时把多轮内容写进同一段文本（两个 Action 加一个
Final Answer），而 `_parse_step()` 原先**先查 `Final Answer`**，一命中就返回，
前面的 Action 全被丢弃——工具没调，答案却带着「数据来源：company_lookup」。

现在改成**先查 Action 后查 Final Answer**：只要文本里有 Action 就先执行，
剩下的交给下一轮重新规划。这个失败模式值得单独记一笔——它不是报错，
是静默产出看起来完全正常的错误答案。
