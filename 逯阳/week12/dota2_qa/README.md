# Dota2 问答 · Subagent 并行分析

用 OpenDota 真实数据回答 Dota2 相关问题：玩家战绩查询、常玩英雄统计、
比对全英雄胜率来推荐该练哪个英雄。主 agent 会自己判断该不该派子调研员并行调查。

范式沿用 `../market_research_subagents`（动态 Orchestrator-Workers），
工具层换成 OpenDota 数据接口，并修掉了那个项目里的几个问题（见 `ARCHITECTURE.md`）。

---

## 跑起来

```bash
cd src
python -m uvicorn serve:app --host 127.0.0.1 --port 8003
# 浏览器打开 http://localhost:8003
```

`.env` 里只需要一个 key：

```
DEEPSEEK_API_KEY=sk-...
```

OpenDota 不强制要 key（匿名 60 次/分）。想提到 300 次/分可以在 `.env` 里加
`OPENDOTA_API_KEY=`。

命令行跑（不启服务，直接看结果）：

```bash
python src/agents.py          # 内置一个推荐类问题
```

---

## 能问什么

| 类型 | 例子 | 会不会派发 |
|---|---|---|
| 单一事实 | `account_id 70388657 最近 10 场打得怎么样` | 不派发，直接调工具（约 4s） |
| 常玩英雄 | `70388657 最常玩的 10 个英雄胜率怎么样` | 不派发 |
| 版本榜 | `现在版本胜率最高的 8 个英雄是谁` | 不派发 |
| 对位克制 | `Anti-Mage 最怕哪几个英雄，又最克谁` | 不派发 |
| **英雄推荐** | `70388657 适合玩什么英雄，推荐几个` | **派发 2~3 个子调研员** |
| 昵称查询 | `Miracle- 这个玩家的段位` | 不派发；**先查职业选手库**，唯一匹配直接定位 |
| 名字+推荐 | `Dendi 适合玩什么英雄` | 先解析身份再派发 |
| **多玩家对比** | `AME 和 m1cke 最近在玩什么英雄，版本热门是谁` | **派发 3 个**，各自查一个人的英雄池 |

判断标准只有一条：**能不能拆成 2 个以上互不依赖的子任务**。跟问法无关，
所以「Dendi 和 SumaiL 谁的英雄池更深，顺手看下当前版本什么英雄强势」这种
一个「推荐/适合」关键词都没有的句子，也会正确派发。

实测（见 `ARCHITECTURE.md` §6）发现真正管用的是 `dispatch_subagents` 自己的工具描述，
不是那条规则——所以工具描述是自动注入的，且主/子 agent 共用一份。

### 不给 ID 时怎么找人

`resolve_player` 的顺序是 **ID → 职业选手库 → 全站搜索**：

1. 参数能当 account_id / SteamID64 解析就直接用
2. 否则在 `/proPlayers` 里按**职业 ID（`name` 字段）**匹配，返回带队伍和国家
3. 都没可靠命中才退回 `/search`，并明确告诉模型「无法判断，去要 ID」

所以问 `Miracle-` 会直接定位到 **Nigma Galaxy 的 Miracle-（105248644）**，
而不是像以前那样返回 5 个匿名 account_id 让你挑。

⚠️ 职业库只有 5,790 条、`is_pro` 为真的 476 条，**不是完整名录**：
实测 `ana`(106809101)、`iceiceice`(84781372) 都不在里面。这种情况会如实说
「职业库里没有，全站有 N 个同名但无法判断」，而不是瞎猜一个。

推荐类问题会走「先打分、再补侧面」两步：`recommend_heroes` 算出权威打分表，
然后派子 agent 分别去查对位克制和版本趋势，最后主 agent 综合。

---

## 七个工具：6 个数据 + 1 个派发

前 6 个在 `tools.py`，`dispatch_subagents` 在 `agents.py`（子 agent 拿不到它，
避免无限递归）。

| 工具 | 作用 | 关键点 |
|---|---|---|
| `resolve_player` | 昵称 / SteamID64 / account_id → 确定是哪个玩家 | **昵称先查职业选手库**，带队伍消歧；同名多人时返回候选 |
| `player_overview` | 段位、总场次、近 10 场战绩 | |
| `player_heroes` | 常玩英雄与个人胜率 | |
| `global_hero_winrates` | 全英雄版本胜率榜 | 接口给的是**次数不是比率**，胜率自己除 |
| `hero_counters` | 某英雄的克制 / 被克制 | 抽样数据，样本门槛取 20 场 |
| `recommend_heroes` | 综合个人胜率与版本胜率给出推荐分 | **分数在代码里算**，不让模型算 |
| `dispatch_subagents` | 把多个互不依赖的子课题并行派出去 | 参数用 `\|` 分隔，最多 4 个 |

推荐分的算法是贝叶斯收缩：`(win + K·版本胜率) / (games + K)`，K=5。
这样「只打 2 场 2 胜」的 100% 胜率不会把「真会玩」挤下去。

---

## 目录

```
dota2_qa/
├── src/
│   ├── opendota.py     数据层：HTTP + 缓存 + 重试 + 限速感知
│   ├── tools.py        工具层：6 个工具，含打分逻辑
│   ├── react_loop.py   ReAct 引擎：解析、截断续写、工具执行
│   ├── agents.py       主 agent + dispatch_subagents 并行派发
│   ├── serve.py        FastAPI + SSE
│   ├── llm_client.py   DeepSeek 调用
│   └── env_load.py     极简 .env 读取（已有环境变量优先）
├── static/
│   ├── index.html      单页前端
│   └── viz/topology.js 拓扑图（零依赖 SVG）
├── tests/
│   ├── check_prompt.py 主提示词静态检查（占位符/硬编码 id/格式契约），不联网
│   ├── regress_prompt.py 4 问题派发回归，看动作序列
│   ├── ab_dispatch_source.py 三个变体定位「派发行为由哪段文字决定」
│   └── test_dom*.js / test_md.js  前端渲染与 SSE 回放
└── outputs/
    ├── cache/          OpenDota 响应缓存（14 条 / 317KB）
    └── serve.log
```

代码量：后端 1,489 行、前端 620 行，全部中文注释。

---

## 实测数字

| 场景 | 耗时 | 说明 |
|---|---|---|
| 单事实（近 10 场） | 4.6s | 1 次工具调用 |
| 版本胜率榜 | 3.3s | 1 次工具调用 |
| 对位克制 | 4.1s | 1 次工具调用，75 个对手 |
| 英雄推荐（SSE 全程） | 17.5s | 2 个子 agent，加速 1.6× |
| 英雄推荐（缓存冷时） | 52.4s | 冷启动要多轮重试，所以有启动预热 |
| 多玩家对比（AME / m1cke） | 91.9s | 3 个子 agent；同题串行需 116.7s |
| 换说法多任务（Dendi / SumaiL） | 71.9s | 3 个子 agent，不含任何「推荐」关键词 |

并行加速比只有 1.6×，不是理论上的 2×——因为子 agent 数量少（2 个），
且主 agent 在派发后自己也补查了两次对位。子 agent 越多越接近线性。

---

## 已知限制

- **这条网络链路很抖**：本机 → 本地代理 → Cloudflare → OpenDota，单次成功率约 1/3，
  TLS 握手就要 1~7s。所以做了 6 次重试 + 50s 总预算 + 启动预热。
  链路正常的环境下不会有这些等待。
- 匿名额度 60 次/分。3 个子 agent 并行时可能撞限速，撞了会按 `Retry-After` 等。
- `/heroes/{id}/matchups` 是**抽样**数据，不是全量对局统计。
