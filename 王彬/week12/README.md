[README.md](https://github.com/user-attachments/files/37103927/README.md)
# 第十二周作业：在自研 Harness 中派发 Subagent

> 作业题目：实现在 Harness 中派发 Subagent。
> 本目录实现了一套**不依赖任何 Agent 编排框架**的自研 ReAct Harness，把「派发子代理」做成模型可直接调用的工具 `subagent`，并用真实大模型完成了一次多子代理联网调研任务。
> 本文只讲三件事：**老师要求的机制如何实现、这次任务中多个子代理如何被调用和运行、任务最终完成了什么结果**。

---

## 一、作业要求与实现结果对照

作业要求出自第 12 周课堂录音（`2026-12-29 21.21 录音.md`，00:54:58–00:56:24），老师强调的原话要点如下（口语中的「哈基斯/主哈桑」按上下文统一记为 Harness）：

1. 「**Subagent 的本质是个工具**」；
2. 「它的执行逻辑是一个单独的函数，**这个 Harness 从代码层面可以跟你的主 Harness 是一样的**」；
3. 「它的**执行返回要作为一个工具返回**，返回给主函数」；
4. 「同时这个过程要**不阻塞你**……主 Harness 是可以干别的、**可以继续调别的工具**的，然后再把 Subagent 的结果拿回来」；
5. 「**不用 DeepSeek 框架，自己写一套**能派发 subagent 的框架」；
6. 「**只派发一轮**……**subagent 就不允许再派发 subagent 了**，可以试一下做这个控制」。

本次实现与实测证据对照如下（所有数字均来自 `outputs/real_task_trajectory.json` 与 `outputs/real_task.log`）：

| 老师强调的要点 | 本 Harness 的实现方式 | 本次真模型运行中的直接证据 |
|---|---|---|
| Subagent 的本质是个工具 | 定义标准 OpenAI Function Calling 工具 `subagent`（及配套的 `collect_subagent`），与 `web_search` 等普通工具放在同一工具列表交给主模型，由主模型自主决定调不调、调几次 | 主 Agent 第 3 轮一次性输出 6 个 `subagent` 工具调用，第 4 轮补发第 6 个（因上一轮 1 个参数 JSON 报错），全程由模型自主决策，非代码写死 |
| 子代理代码逻辑可与主 Harness 一样 | 主、子共用同一个 `run_agent()` 异步 ReAct 循环（`agent_loop.py`）。区别仅在于子代理新起独立的 `messages`、使用子代理系统提示词、携带裁剪后的工具子集、`depth=1` | 6 个子代理全部独立跑满 3 轮 LLM（2 轮并发 `web_search` + 第 3 轮无工具调用输出结论），各自独立完成检索与总结 |
| 子代理返回作为工具返回给主函数 | 子代理最终文本结论封装成标准 `{"role": "tool", "tool_call_id": ..., "content": ...}` 消息回填主对话；`collect_subagent` 一次性汇总多份结论 | 第 6 轮 `collect_subagent` 于 257.10s 返回 12,935 字符（6 份结论合并）作为工具消息进入主上下文，主模型第 7 轮据此写出 6,254 字最终报告 |
| 派发过程不阻塞，主 Agent 可以继续调别的工具 | `run_in_background=true` 时用 `asyncio.create_task` 后台运行子代理，`subagent` 工具 **0ms** 立即返回子代理句柄 ID；主循环继续推进 | 168.41s 主 Agent 派发后立即拿到句柄；在 6 个子代理尚未跑完时（207.45s 才完成第 1 个），主 Agent 于 182.60s–183.03s 自己并行调用了 3 次 `web_search` 补充行业数据 |
| 不用 DeepSeek 框架，自己写一套 | 自研 ReAct 循环、工具调度、并发与回收逻辑（`agent_loop.py`、`subagent.py`），仅用 Python 标准库 `asyncio` 与 `urllib` 请求模型 HTTP 接口。**这里调用的是 DeepSeek 模型 API，不是 DeepSeek 的 Agent/Harness 框架**；未使用 LangGraph、AutoGen 等框架 | 模型为 `deepseek-v4-pro`（Function Calling），全部消息序列拼装、工具解析、`tool_call_id` 回填、子代理生命周期由本仓库代码完成 |
| 只派发一轮：subagent 不允许再派发 subagent | 双重保险：① 当 `depth >= max_depth`（默认 `max_depth=1`）时，子代理的 `openai_tools()` 里**直接不放进** `subagent`/`collect_subagent`；② 运行时 `call()` 再设硬闸，即使强行调用也返回 `error_type="forbidden"` | 本次 6 个子代理的工具 Schema 均只有 `web_search`，`subagent_tool_offered` 全部为 `False`。离线自检中模拟子代理强行调用 `subagent` **3/3 次全部被运行时拦截（forbidden）**，子代理总数保持 3→3 不变 |

**本次运行一句话结论**：真实模型 `deepseek-v4-pro` 接到「找出全球商业化成熟的 Top5 AI 虚拟人 App，并用多个 subagent 分析各自的商业化独特机制」这一自然语言任务后，自主完成定名单、派子代理、容错重试、后台期间自己补搜、收齐 6 份子报告并横向汇总，退出码 0，全程总耗时 **353.47s**。

---

## 二、核心机制设计（只讲老师关心的原理）

### 2.1 一次完整的 Subagent 调用在消息层面长什么样

Subagent 没有特殊魔法，本质就是一轮普通的工具调用，只是这个工具内部又跑了一套完整的 `run_agent` 循环。消息序列如下（严格遵循 OpenAI Function Calling 格式）：

```json
[
  {"role": "user", "content": "找出 Top5 AI 虚拟人 App，并用多个 subagent 分析商业化机制……"},

  {"role": "assistant", "content": null,
   "tool_calls": [
     {"id": "call_01", "type": "function", "function": {"name": "subagent", "arguments": "{\"prompt\":\"调研 Tipsy……\",\"run_in_background\":true,\"tools\":[\"web_search\"]}"}},
     {"id": "call_02", "type": "function", "function": {"name": "subagent", "arguments": "{\"prompt\":\"调研 Talkie/星野……\",\"run_in_background\":true,\"tools\":[\"web_search\"]}"}}
   ]},

  {"role": "tool", "tool_call_id": "call_01", "content": "已在后台启动子代理 sa_1……"},
  {"role": "tool", "tool_call_id": "call_02", "content": "已在后台启动子代理 sa_2……"}
]
```

协议上的硬性约束是：**同一轮 assistant 消息里的多个 `tool_calls` 必须全部紧跟对应的 `role="tool"` 消息**（每条靠 `tool_call_id` 与上面的调用 ID 一一对应），缺一个或顺序错乱都会被模型接口以 400 拒绝。因此主循环先整体 append assistant 消息，再用 `asyncio.gather` 并发执行工具、按原顺序 append 每条 tool 结果。

第 6 步 `collect_subagent` 被调用时，它并发 `await asyncio.gather` 等待这批子代理完成，把每个子代理的最终结论拼进一条 `role="tool"` 消息返回给主模型：

```text
【collect_subagent 回收结果 · 本次返回 6 份结论】

[子代理 sa_1 · done · 耗时 55.19s · 工具调用 8 步]
<sa_1 的 2,000 字左右结构化结论>
...（其余 5 个子代理同理）...
```

随后主模型看到 6 份结论已在上下文里，不再调用工具，直接生成最终回答，循环结束（`run_agent` 的退出条件即模型返回消息中不再含 `tool_calls`）。

### 2.2 两个工具的定义与分工

| 工具 | 参数 | 行为 |
|---|---|---|
| `subagent` | `prompt`（必填，自包含子任务描述）<br>`run_in_background`（bool，默认 `false`）<br>`tools`（可选字符串数组，收窄子代理可用基础工具） | `true`：后台 `create_task` 跑子代理，立即返回句柄 ID（如 `sa_1`），不等待结论；<br>`false`：等待该子代理完成并直接把结论作为本次工具返回（同一轮多个 `false` 调用也会由 `asyncio.gather` 并发执行） |
| `collect_subagent` | `subagent_ids`（子代理 ID 数组，空则取该主代理全部未收结果）<br>`timeout`（默认 120 秒） | 并发等待指定子代理完成，将结论作为一次工具消息统一回填；按 `spawner_id` 校验归属，避免跨主代理误收；标记 `collected=True` 防重复收取 |

配套保护机制：

- **并发配额控制**：用 `asyncio.Semaphore(max_concurrency)` 限制同时在跑的子代理数，超出配额的子代理处于排队状态，并记录 `queue_wait_ms`。本次设置 `max_concurrency=5`，第 6 个子代理实际排队了 **31.53s**（见后文时间线实证）。
- **上下文隔离与压缩**：子代理**看不到主 Agent 的对话历史**，只能看到主 Agent 写给它的那段 `prompt`；它在子上下文里吸收全部网页原文（本次 6 个共 **237,858 字**），最后只回传精炼结论（共 **12,434 字**），避免主上下文被搜索原文撑爆。
- **防呆收尾（auto-drain）**：若主模型在还有未收后台子代理时就直接输出答案，Harness 会自动调用 `collect_subagent` 收回结果并提示它继续整合（本次主模型主动收齐了，`auto_drains=0`；离线自检专门测试了「故意不收结果」并成功触发 `auto_drains=1`）。
- **权限收窄**：子代理默认只给只读检索类工具（本次主 Agent 通过 `tools=["web_search"]` 只给联网搜索权限），`memory_write` 等写入权限默认不对子代理开放；模型若申请越权工具会被剔除。
- **容错与自修复**：工具参数 `json.loads` 失败不会抛出异常中断主流程，而是封装成 `error_type="bad_json"` 的工具消息返回给模型，让模型下一轮自行修正参数（本次真实发生 1 次并成功自愈，见 4.2 节）。

---

## 三、本次任务与运行参数

### 3.1 下发的自然语言任务

用户原始需求：

> 1、找到当前商业化比较成熟的，全球 top5，海内外的 AI 虚拟人 APP 产品；
> 2、使用多个 subagent，分析当前各个 AI 聊天、陪伴虚拟人产品，他们的不同的商业化独特机制，有什么产品、货币是什么、如何营销。

为让主模型明确「先核实名单 → 给每个产品派独立子代理 → 并行跑 → 最后横向汇总并标注来源口径」，传入主 Agent 的任务文本为：

```text
请完成以下两步任务：
1、找到当前商业化比较成熟的，全球top5，海内外的AI虚拟人APP产品（要求名单覆盖海外市场与中国市场头部代表；请先用 web_search 核实 2025-2026 年最新商业化收入/内购流水、用户规模或权威行业报告等证据来确定名单，明确写出你采用的 Top5 评选口径与候选依据）。
2、使用多个 subagent 并行分析当前各个AI聊天、陪伴虚拟人产品，他们不同的商业化独特机制：有什么产品（会员/增值服务及具体价格档位）、货币是什么（虚拟货币名称、充值兑换汇率、消耗场景与特殊经济设计）、如何营销（获客投放、社媒达人、UGC共创/梗传播、IP联名、社区或创作者生态等）。请给每个入选产品派一个子代理（一次性并行派多个子代理），由子代理各自用 web_search 深挖查证后回传精炼结论，最后由你横向汇总对比并注明关键数据来源与统计日期。
```

### 3.2 运行参数

| 项目 | 取值 |
|---|---|
| 模型 | `deepseek-v4-pro`（DeepSeek 官方接口，开启 Function Calling） |
| 模式 | `profile="general"`（通用联网调研人设，`--general` 开启），`mock=False`（真模型） |
| 最大派发深度 `max_depth` | `1`（主 Agent `depth=0` 可派；子代理 `depth=1` 不可再派） |
| 子代理最大并发数 `max_concurrency` | `5` |
| 主 Agent 可用工具 | `web_search`、`calculate`、`memory_search`、`memory_write`、`session_search`、以及工具 `subagent` / `collect_subagent` |
| 子代理实际获得工具 | `web_search`（主模型在调用 `subagent` 时通过 `tools` 参数主动指定） |
| 子代理预算 | 单个子代理 `max_steps=14`、`timeout=240s` |
| 运行命令 | `python -u main.py --general --max-concurrency 5 "<上方任务文本>"` |
| 运行结果 | 退出码 `0`，总墙钟耗时 `353.47s`（主 Agent 自身 `duration_ms=353,345`） |

API Key 通过环境变量 `LLM_API_KEY`（或作业目录之外的本地配置文件）注入，不写入代码、日志与本文档；提交作业无需附带 Key。

---

## 四、多个 Subagent 调用、运行与回收的完整过程实录

### 4.1 主 Agent 七轮决策全过程

下表按主 Agent 的 7 次 LLM 请求还原整个任务推进（「完成/回填时刻」指该批工具结果进入主对话消息列表的相对秒数；单个工具的耗时见对应说明）：

| 轮次 | 完成/回填时刻（距启动） | 主模型本轮决策（工具调用） | 工具执行与回填情况 | 本轮说明 |
|---|---|---|---|---|
| 第 1 轮 | 22.43s（21.98s 发起） | 并行 4 次 `web_search`：全球收入榜 Sensor Tower、国内 AI 陪伴榜（星野/猫箱/筑梦岛）、Character.AI 收入与订阅价、MiniMax Talkie/星野收入与 MAU | 4 次全部 OK，单次耗时 351–449ms，分别回填 4,576 / 4,310 / 3,575 / 3,385 字 | 先自己搜证据定候选池，不盲目拍脑袋派任务 |
| 第 2 轮 | 52.38s（51.90s 发起） | 再并行 4 次 `web_search`：PolyBuzz 收入/MAU、Replika 收入/订阅价、腾讯筑梦岛模式、2026 全球 AI 陪伴收入排行 | 4 次全部 OK，单次耗时 382–474ms，回填 3,339–4,482 字 | 补齐候选产品收入与榜单证据 |
| 第 3 轮 | 168.41s | 一次性发出 **6 个 `subagent` 调用**，全部设 `run_in_background=true`、`tools=["web_search"]` | **前 5 个成功**：`0ms` 返回 230 字句柄回执，生成 `sa_1`~`sa_5`；**第 6 个失败**：`bad_json`，返回 67 字报错 | 模型一口气写 6 段长 prompt 时第 6 段 JSON 漏了分隔符 |
| 第 4 轮 | 175.91s | 看到第 6 个 `bad_json` 报错后，重新发起 Tipsy 的 `subagent` 调用 | `0ms` 返回 OK，生成 `sa_6`（prompt 780 字） | **模型自修复成功**，无需人工干预 |
| 第 5 轮 | 183.03s（182.60s 发起） | 子代理仍在后台运行，主 Agent 并行调 **3 次 `web_search`**：Sensor Tower 2026 年 7.6 亿美元行业报告、Talkie 星钻充值抽卡、猫箱猫粮充值 | 3 次全部 OK，耗时 367–429ms，回填 4,312 / 4,228 / 4,263 字 | **实证「主 Harness 不阻塞、可以继续调别的工具」** |
| 第 6 轮 | 257.10s（199.08s 发起） | 调 `collect_subagent(subagent_ids=["sa_1".."sa_6"], timeout=240)` | 并发等待 **58.02s** 后一次性返回 OK，回填 **12,935 字符** | 从 199.08s 等到最晚的子代理 `sa_6` 在 257.10s 交卷 |
| 第 7 轮 | 353.41s | 不再调用任何工具，直接输出最终答案 | 纯文本生成阶段约 96.31s，输出 **6,254 字** 横向对比报告 | 任务完成，`forced_summary_used=False`（未触发步数兜底） |

主 Agent 整体指标：LLM 7 轮、工具步 19 次、累计 prompt tokens 186,680、累计 completion tokens 20,870、主上下文峰值单次 prompt **48,209 tokens**，主上下文累计接收工具回填文本 **59,695 字符**。

#### 第 3 轮的真实容错插曲（`bad_json` 自修复）

- 主模型第 3 轮同时生成 6 个 `subagent` 工具调用，前 5 个 JSON 正常解析并立即返回句柄，第 6 个返回：
  ```text
  工具参数不是合法 JSON：Expecting ',' delimiter: line 1 column 861 (char 860)
  ```
- Harness 把这条 67 字的报错**当作正常的 `role="tool"` 消息**回填给主模型（不抛栈、不终止任务）；主模型在第 4 轮读懂报错后，单独重新生成 Tipsy 的子任务 prompt 并调用成功（`sa_6` 于 175.91s 创建）。
- 这也解释了为什么这次一共出现了 6 个子代理：首轮主模型把 Character.AI 等 5 个产品列为正选 Top5，把新晋高收入的 Tipsy 列为「候补/观察席」，但为稳妥起见给正选 5 个和候补 Tipsy **都派了子代理**（第 6 个本来派的就是 Tipsy，因 JSON 报错延后到第 4 轮成功派出）。

#### 后台派发的真实返回内容（立即返回，不等子代理跑完）

`subagent` 工具在 `run_in_background=true` 时返回给主模型的原文如下（这就是主 Agent 在子代理运行期间能继续干活的直接原因——它手里立刻拿到了「任务已受理」的工具结果，而不是干等）：

```text
已在后台启动子代理 sa_1。
任务摘要：你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【Character.AI】（开发商 Character Technologies，美国，全球 AI 角色聊天/陪伴品类的开创者，2026 年已进入破...
它现在正在独立运行，你可以立即继续做其他事或调用其他工具；准备好后调用 collect_subagent(subagent_ids=["sa_1"]) 收取它的最终结论。
```

### 4.2 主 Agent 传给子代理的 Prompt 原文

因为子代理看不到主对话历史，`subagent` 的 prompt 必须自包含。主模型写的 prompt 统一包含：**产品定位与背景数据 → ① 产品与价格档位 → ② 货币体系与特殊经济设计 → ③ 营销获客与留存 → ④ 关键收入数据与统计口径 → 输出字数与格式约束（500~700 字、四小点、附来源链接和发布日期、不要贴大段原文）**。

以 `sa_6`（Tipsy）收到的完整 prompt 为例（780 字，与轨迹记录逐字一致）：

```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【Tipsy】（开发商星河觉醒/中国团队，主攻美国市场，2026 年 8 月超越韩国 Zeta 登顶全球 AI 陪伴细分品类收入第一，2026 年 9 月海外收入超 2500 万美元、美国用户贡献超 50%、Q3 收入环比增长 245%、ARPPU 约 100 美元，已成为独角兽，主打「轻熟龄女性/姐姐用户」市场）。请务必联网搜索查证以下四类信息（中英文关键词都试，如 "Tipsy AI companion revenue 2026"、"Tipsy app subscription price"、"Tipsy 星河觉醒 商业化 虚拟货币"、"Tipsy marketing TikTok"）：

① 产品/会员/增值服务：订阅/会员档位与价格（月/季/年，注明货币）、其他付费项（语音通话、图像/视频、剧情解锁、礼物等）。
② 虚拟货币体系：货币名称、充值档位与兑换汇率、消耗场景（抽卡/gacha、解锁剧情/关系、礼物打赏、外观装扮、加速生成等）、是否有打榜、创作者分成、二级交易等特殊经济设计；其「高 ARPPU（约 100 美元）」是靠什么付费设计撑起来的，请重点查证。
③ 营销获客与留存：如何精准获客（TikTok/Facebook/Google 买量、达人种草、「轻熟龄女性」人群定位）、UGC/梗传播、IP 联名、创作者生态与留存机制。
④ 关键商业化数据：月收入/海外收入、美国占比、MAU、下载量、ARPPU、估值等，注明时间与口径（Sensor Tower/白鲸出海/娱乐资本论/Z Finance 等）。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

<details>
<summary>点击展开查看其余 5 个子代理收到的完整 Prompt 原文（sa_1 ~ sa_5）</summary>

**sa_1（Character.AI）**：
```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【Character.AI】（开发商 Character Technologies，美国，全球 AI 角色聊天/陪伴品类的开创者，2026 年已进入破产重组、部分资产被收购，但仍有约 1200 万 MAU 且商业化在跑）。请务必联网搜索并查证以下四类信息（中英文关键词都试，比如 "Character.AI c.ai+ subscription price 2025 2026"、"Character.AI revenue 2025 monthly"、"Character.AI advertising 2025"、"Character.AI voice calls price"）：

① 产品/会员/增值服务：具体付费档位与价格（如 c.ai+ 订阅的月费/年费、是否单独收语音通话费、是否有按次付费或 B 端 API），注明货币与时间。
② 虚拟货币/经济体系：Character.AI 是否有虚拟货币/代币体系（如 coins/gems）；若无，请明确说「无，纯订阅+广告」，并说明其特殊经济设计（免费额度、消息速率限制、跳过等待等）。
③ 营销获客与留存：靠什么获客（UGC 角色、IP/动漫游戏角色、社媒/Reddit/Discord/TikTok 梗传播、网红引流）、社区与创作者生态如何运作。
④ 关键商业化数据：收入（订阅 vs 广告拆分）、MAU、付费率等，注明统计时间与口径（第三方估算 vs 官方/破产法院文件）。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

**sa_2（Talkie / 星野）**：
```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【Talkie（海外版）与星野（国内版）】（开发商 MiniMax，中国大模型公司；Talkie 面向海外，星野面向中国大陆，同一条 AI 角色互动产品线，2025 年前九个月两产品合计收入约 1875 万美元、平均 MAU 约 2000 万，Talkie 于 2026 年 11 月被苹果全球下架）。请务必联网搜索查证以下四类信息（中英文关键词都试，如 "Talkie MiniMax subscription price diamonds gacha"、"星野 星钻 充值 抽卡 价格"、"Talkie revenue 2025"、"星野 创作者 分成"）：

① 产品/会员/增值服务：Talkie 与星野各自的订阅/会员档位与价格（月/年，注明货币）、其他付费项目（语音通话、图像/视频生成、剧情解锁等）。
② 虚拟货币体系：货币名称（Talkie 的 coins/diamonds？星野的星钻/星尘？请查证）、充值档位与兑换汇率（如 1 美元/1 元=多少币）、消耗场景（抽卡/gacha 盲盒、购买角色卡、解锁剧情、礼物打赏、外观装扮、加速生成等），以及是否有「打榜/排行」「二级交易/转卖」或「创作者分成」等特殊经济设计。
③ 营销获客与留存：海外 Talkie 的买量渠道（TikTok/Meta/Google 等）、达人/KOL、UGC 角色共创、IP 联名（动漫/偶像/影视）、创作者生态与拉新激励；国内星野的抖音/小红书等社媒打法。
④ 关键商业化数据：收入（订阅 vs 在线营销/广告拆分）、MAU、付费率（招股书口径约 6.9%）、ARPPU 等，注明时间与口径（招股书/HKEX 上市文件、Sensor Tower 等）。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

**sa_3（PolyBuzz）**：
```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【PolyBuzz】（前身 Poly.AI/PolySpeak，开发商作业帮旗下 Cloud Whale Interactive Technology，中国团队出海产品，主打 AI 聊天与角色扮演，拥有 2000 万+ AI 角色、约 1200 万 MAU、累计约 6000 万下载，Nvidia 领投 1.2 亿美元，2025 年一度登顶出海 AI 社交收入榜）。请务必联网搜索查证以下四类信息（中英文关键词都试，如 "PolyBuzz subscription price coins gacha"、"PolyBuzz Poly.AI revenue 2025 2026"、"PolyBuzz advertising strategy complaints"、"PolyBuzz creator economy"）：

① 产品/会员/增值服务：订阅/会员档位与价格（月/年，注明货币）、其他付费项（解锁消息、语音、图像/视频、去除广告等）。
② 虚拟货币体系：货币名称（coins/diamonds/credits？）、充值档位与兑换汇率、消耗场景（抽卡/gacha、解锁角色与剧情、礼物、外观、加速等）、是否有创作者分成、角色卡交易、抽卡保底等特殊经济设计。
③ 营销获客与留存：IAA（广告变现）+IAP 混合策略如何落地、买量渠道（TikTok/Google/Facebook）、拉美/巴西等本地化打法、达人/KOL、UGC 角色共创与梗传播、IP 角色（动漫/游戏/影视）引入、社区与创作者生态。
④ 关键商业化数据：月收入/内购流水/广告收入、MAU、下载量、付费率等，注明时间与口径（Z Finance/点点数据/Sensor Tower/非凡产研等）。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

**sa_4（猫箱）**：
```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【猫箱】（开发商字节跳动/抖音集团，中国国内 AI 陪伴/角色互动应用，2026 年一季度中国 iOS 生成式 AI 应用收入榜第一，iOS 内购累计超 2200 万美元，MAU 约 100–200 万，女性用户为主、靠情绪价值付费，赚钱效率约为即梦 AI 的 5 倍）。请务必联网搜索查证以下四类信息（中文关键词为主，如 "猫箱 会员 价格 猫粮 充值"、"猫箱 收入 2026 iOS"、"猫箱 抽卡 剧情 付费"、"猫箱 抖音 营销 女性用户"）：

① 产品/会员/增值服务：会员档位与价格（月/季/年，人民币）、其他付费项（小说/剧情单章付费、语音、抽卡、装扮等）。
② 虚拟货币体系：货币名称（「猫粮」？请查证）、充值兑换汇率（公开报道称 1 元=100 猫粮，请核实）、消耗场景（解锁小说/剧情章节、抽卡/gacha、礼物、装扮、加速等）、是否有打榜/排行、创作者分成、抽卡保底等特殊经济设计。
③ 营销获客与留存：如何靠抖音生态获客、针对女性/00 后/35+ 用户的内容打法、短剧/小说 IP 联动、达人种草、UGC 角色共创、社区运营与拉新激励。
④ 关键商业化数据：iOS 内购收入/累计流水、MAU、付费率、ARPU、单用户付费效率（对比即梦/星野/筑梦岛）等，注明时间与口径（Sensor Tower/点点数据/虎嗅 DT 商业观察等）。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

**sa_5（Replika）**：
```text
你是「AI 虚拟人/陪伴 App 商业化调研」子代理。请用 web_search 联网深挖【Replika】（开发商 Luka Inc.，美国，2017 年上线的 AI 虚拟伴侣鼻祖，累计约 4000 万注册用户，创始人 Eugenia Kuyda 已离任创业）。请务必联网搜索查证以下四类信息（英文关键词为主，如 "Replika Pro price 2025 monthly yearly"、"Replika gems coins store"、"Replika revenue ARR 2024 2025"、"Replika marketing"）：

① 产品/会员/增值服务：Replika Pro 订阅档位与价格（月/年/终身一次性，注明货币，公开资料约 $19.99/月，请核实）、免费版与 Pro 的区别、其他付费项（语音通话、AR 模式、角色定制等）。
② 虚拟货币体系：货币名称（Gems 和 Coins？请查证两种的区别）、充值兑换汇率、消耗场景（购买衣服/外观、性格/兴趣特质、房间装饰、解锁关系模式如恋爱模式等）、是否有抽卡或创作者分成等特殊经济设计。
③ 营销获客与留存：如何获客（情绪陪伴/心理健康定位、媒体报道、口碑/社群、Reddit/Facebook 用户社区、网红测评）、留存机制（长期关系、记忆、纪念日仪式感）、用户自传播。
④ 关键商业化数据：收入（ARR/月流水/订阅用户/付费率），注意不同统计口径（官方 vs 商店流水）差异，注明时间与口径。

输出要求：500~700 字结构化中文，分四小点（①②③④），结尾附 2~4 条关键来源（标题＋链接＋发布日期）。不要贴大段网页原文。
```

</details>

### 4.3 六个子代理的并行时间线与并发配额实证

按轨迹中的真实毫秒数绘制的时间线（`o`=创建、`░`=排队等并发名额、`█`=实际运行、`|`后空格`=已完成`）：

```text
时间(秒): 165        180        195        210        225        240        255
sa_1 Character.AI | o████████████████████████████|                     | 排队0.0s 运行55.2s
sa_2 Talkie/星野 | o██████████████████████████████████████|           | 排队0.0s 运行74.5s
sa_3 PolyBuzz    | o██████████████████████████|                       | 排队0.0s 运行49.9s
sa_4 猫箱        | o███████████████████████|                          | 排队0.0s 运行45.1s
sa_5 Replika     | o████████████████████|                             | 排队0.0s 运行39.0s
sa_6 Tipsy       |     o░░░░░░░░░░░░░░░░██████████████████████████|   | 排队31.5s 运行49.7s
主Agent 后续工作   |     ----*-------                                   | *183s并行补搜 / -至199s / 199-257s collect等待
```

这张时间线同时证明了两件事：

1. **并行与重叠真实发生**：`sa_1`~`sa_5` 在 168.408s–168.409s 几乎同时起跑，运行区间高度重叠。最大同时运行的子代理数为 **5**。
2. **Semaphore 并发配额精准生效**：`sa_6` 创建于 175.913s，此时前 5 个名额已占满，它进入排队（`queue_wait_ms = 31,534ms`）；**207.447s `sa_5` 完成释放名额，`sa_6` 恰好在 207.447s 立即启动**（排队耗时与「`sa_5` 完成时刻 - `sa_6` 创建时刻」精确吻合）。

各子代理生命周期与消耗汇总：

| ID | 调研对象 | 创建时刻 | 开始运行 | 完成时刻 | 排队耗时 | 自身运行耗时 | LLM 轮数 / 工具步 | 吸收网页原文字符 | 回传结论字符 | 峰值 prompt tokens | 可见 `subagent` 工具 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `sa_1` | Character.AI | 168.406s | 168.408s | 223.595s | 0.002s | 55.186s | 3 轮 / 8 步 | 45,253 | 2,564 | 20,379 | 否 |
| `sa_2` | Talkie / 星野 | 168.407s | 168.409s | 242.953s | 0.002s | 74.543s | 3 轮 / 8 步 | 39,176 | 1,855 | 22,170 | 否 |
| `sa_3` | PolyBuzz | 168.407s | 168.409s | 218.286s | 0.002s | 49.876s | 3 轮 / 8 步 | 35,116 | 2,143 | 16,703 | 否 |
| `sa_4` | 猫箱 | 168.407s | 168.409s | 213.499s | 0.002s | 45.090s | 3 轮 / 6 步 | 32,896 | 1,690 | 21,368 | 否 |
| `sa_5` | Replika | 168.408s | 168.409s | 207.447s | 0.001s | 39.037s | 3 轮 / 8 步 | 40,661 | 2,240 | 14,011 | 否 |
| `sa_6` | Tipsy | 175.913s | 207.447s | 257.099s | **31.534s** | 49.652s | 3 轮 / 8 步 | 44,756 | 1,942 | 25,169 | 否 |

汇总指标：

- **并行收益**：6 个子代理自身运行耗时之和为 **313.384s**；从首个子代理启动（168.408s）到最后一个子代理完成（257.099s）的并行窗口跨度仅 **88.691s**，耗时压缩为原来的 **28.3%**（按「耗时总和 ÷ 并行窗口」计算的等效加速比为 **3.53x**；若 6 个任务严格串行执行需约 313.4s 子任务时间，且主 Agent 在此期间无法并行推进自己的检索）。
- **上下文隔离收益**：子代理们在各自上下文里共吸收了 **237,858 字**网页原文，主上下文最终只接收 **12,434 字**结论，**上下文压缩比 19.13x**。主 Agent 峰值单次输入为 **48,209 tokens**，而 6 个子代理各自峰值之和为 119,800 tokens——脏活和中间搜索噪音全部隔离在子上下文，随子代理结束即释放。

完成先后顺序（日志实录）：

```text
[207.45s] 子代理完成 sa_5（Replika）     状态=done 自身耗时=39.04s
[213.50s] 子代理完成 sa_4（猫箱）       状态=done 自身耗时=45.09s
[218.29s] 子代理完成 sa_3（PolyBuzz）   状态=done 自身耗时=49.88s
[223.59s] 子代理完成 sa_1（Character.AI）状态=done 自身耗时=55.19s
[242.95s] 子代理完成 sa_2（Talkie/星野） 状态=done 自身耗时=74.54s
[257.10s] 子代理完成 sa_6（Tipsy）      状态=done 自身耗时=49.65s（另含31.53s排队）
[257.10s] collect_subagent 返回 OK，回填 12,935 字（耗时 58,020ms）
[353.41s] 主 Agent 给出最终答复（6,254 字）
```

`collect_subagent` 在 199.08s 发起时，**此时 6 个子代理一个都还没完成**（最早的 `sa_5` 也要到 207.45s 才完成）。它用 `asyncio.gather` 并发挂起等待，不会按顺序卡死：每个子代理完成即脱离等待，最后在 257.10s 收齐 6 份结论一次性回填给主模型。

### 4.4 单个子代理内部是怎么跑的（以 sa_6 Tipsy 逐步解剖）

子代理内部就是一套独立的 `run_agent` ReAct 循环（`depth=1`、只给 `web_search` 工具、系统提示词要求回传带来源的结构化结论）。以 `sa_6` 为例：

- **第 1 轮 LLM（207.45s 启动 → 210.77s 返回决策）**：子模型阅读 Tipsy 任务 prompt 后，在一轮 assistant 消息里**同时发出 4 个 `web_search` 工具调用**，Harness 用 `asyncio.gather` 并发执行，211.41s 全部回填完毕：

| 顺序 | 子模型生成的搜索词 `query` | `count` | 单次延迟 | 回填字符 |
|---|---|---|---|---|
| 1 | `Tipsy AI companion app revenue 2026 subscription price` | 8 | 345ms | 5,944 |
| 2 | `Tipsy 星河觉醒 AI陪伴 商业化 虚拟货币 充值` | 8 | 637ms | 5,806 |
| 3 | `Tipsy app ARPPU 100美元 海外收入 2500万美元 Sensor Tower` | 8 | 456ms | 5,759 |
| 4 | `Tipsy AI marketing TikTok 轻熟龄女性 姐姐 获客` | 8 | 395ms | 5,740 |

- **第 2 轮 LLM（211.41s → 227.84s 返回决策）**：子模型读完第一轮 23,249 字搜索结果，判断「红宝石/蓝宝石汇率、订阅档位、苹果下架后的网页充值、创作者分佣」还需补证，再次并发发出 4 个搜索，228.31s 全部回填：

| 顺序 | 子模型生成的搜索词 `query` | 单次延迟 | 回填字符 |
|---|---|---|---|
| 1 | `Tipsy Chat 红宝石 蓝宝石 硬币 兑换 充值 档位 价格` | 429ms | 4,237 |
| 2 | `Tipsy Chat subscription $4.9 $14.9 $44.9 gems tokens 199` | 369ms | 5,949 |
| 3 | `Tipsy Chat 苹果下架 原因 网页端 内购 一次性购买 93%` | 392ms | 5,872 |
| 4 | `Tipsy Chat 创作者 分佣 邀请码 3% 硬币 经济系统` | 466ms | 5,449 |

第 2 轮 4 次并发总耗时约 0.47s（取决于最慢的一次请求 466ms）。

- **第 3 轮 LLM（228.31s → 257.099s）**：子模型基于两轮共 44,756 字原文生成 **1,942 字**结构化结论（①产品/价格 ②宝石体系与高 ARPPU 原因 ③Meta 广告+TikTok 邀请码分佣 ④收入与估值口径 + 来源链接和日期），消息中无 `tool_calls`，`run_agent` 正常退出，`status="done"`，任务句柄等待 `collect` 回收。

其余 5 个子代理内部也遵循同样的「2 轮并发检索 + 1 轮总结输出」模式，各自两轮搜索词如下（均由子模型自己生成，不是预设写死）：

<details>
<summary>展开查看 sa_1 ~ sa_5 的全部搜索关键词</summary>

- **sa_1（Character.AI，第 1 轮 5 个 + 第 2 轮 3 个，共吸收 45,253 字）**
  - 第 1 轮：`Character.AI c.ai+ subscription price 2025 2026 monthly annual`、`Character.AI revenue 2025 monthly MAU paid users`、`Character.AI advertising 2025 ads revenue`、`Character.AI voice calls price per minute 2025`、`Character.AI coins gems virtual currency tokens`
  - 第 2 轮：`Character.AI user generated characters growth marketing TikTok Reddit creators 2025`、`Character.AI creator program monetization content creators 2025`、`Character.AI 1200万 MAU 破产 迪士尼 收购 2026`
- **sa_2（Talkie/星野，第 1 轮 4 个 + 第 2 轮 4 个，共吸收 39,176 字）**
  - 第 1 轮：`Talkie MiniMax subscription price diamonds gacha monetization`、`星野 星钻 充值 抽卡 价格 MiniMax`、`Talkie revenue 2025 MiniMax monthly active users paying users`、`星野 创作者 分成 抖音 小红书 推广 MiniMax`
  - 第 2 轮：`Talkie app TikTok ads user acquisition marketing KOL anime IP collaboration MiniMax`、`星野 星守望计划 创作者分成 订阅 收益`、`Talkie 星野 收入 广告 订阅 内购 招股书 1875万美元 拆分`、`Talkie diamonds recharge tiers price "diamonds" card gacha secondary market trading`
- **sa_3（PolyBuzz，第 1 轮 4 个 + 第 2 轮 4 个，共吸收 35,116 字）**
  - 第 1 轮：`PolyBuzz subscription price coins gacha Premium`、`PolyBuzz Poly.AI revenue 2025 Sensor Tower monthly`、`PolyBuzz advertising strategy ads complaints IAA IAP`、`PolyBuzz creator economy character card sharing revenue share`
  - 第 2 轮：`PolyBuzz coins Opals what are they used for gacha pity spin`、`PolyBuzz coin pack prices $0.99 $4.99 $19.99 recharge rate`、`PolyBuzz Brazil LATAM marketing TikTok ads localization strategy`、`PolyBuzz 金币 钻石 抽卡 创作者分成 变现`
- **sa_4（猫箱，第 1 轮 4 个 + 第 2 轮 2 个，共吸收 32,896 字）**
  - 第 1 轮：`猫箱 会员 价格 猫粮 充值`、`猫箱 收入 2026 iOS 生成式AI应用 收入榜`、`猫箱 抽卡 剧情 付费 虚拟货币`、`猫箱 抖音 营销 女性用户 情绪价值`
  - 第 2 轮：`猫箱 创作者 分成 收益 角色 装扮 抽卡 保底`、`猫箱 女性用户 占比 付费率 ARPU 单用户收入 即梦 星野`
- **sa_5（Replika，第 1 轮 4 个 + 第 2 轮 4 个，共吸收 40,661 字）**
  - 第 1 轮：`Replika Pro price 2025 monthly yearly lifetime subscription cost`、`Replika gems coins difference store what to buy`、`Replika revenue ARR 2024 2025 subscribers Luka Inc`、`Replika marketing user acquisition growth Reddit community mental health`
  - 第 2 轮：`Replika annual revenue estimate million 2024 Sacra paying subscribers`、`Replika gems pack price $0.99 $19.99 purchase store`、`Replika user acquisition growth TikTok ads influencer mental health companionship`、`Replika Ultra tier features 2025 vs Pro Platinum`

</details>

---

## 五、任务完成结果

### 5.1 名单口径说明与调整（Character.AI → Tipsy）

- **首轮真模型自主结果**：模型按「商业成熟度 + 收入可交叉验证 + 海内外市场覆盖」口径，选出正选 Top5 为 **Character.AI、Talkie/星野、PolyBuzz、猫箱、Replika**，并把 2026 年收入表现最强的新晋产品 **Tipsy** 列为「候补/观察席」，实际派发 6 个子代理把 6 家全部调研完成（见 `outputs/real_task_report.md`）。
- **按用户后续指令调整后的最终正选名单**：将 Character.AI 替换为 **Tipsy**，最终正选 Top5 为 **Tipsy、Talkie/星野、PolyBuzz、猫箱、Replika**。这 5 家恰好都同时具备「订阅 + 虚拟币/内购」双轨变现（或订阅+广告高流水），货币机制差异更鲜明。基于 6 个子代理已回传的结论，重新生成的最终交付报告保存在 **`outputs/top5_tipsy_report.md`**（本次替换属于名单口径调整与汇总重生成，不改写子代理原始调研事实）。

### 5.2 最终 Top5「产品 / 货币 / 营销」核心结论表

> 数据口径提醒：「IAP 流水/内购收入」指 Sensor Tower / AppMagic 等第三方估算的应用商店**毛流水（未扣平台约 30% 分成）**；「招股书收入」为公司账面净收入口径。两者不能直接横向相减。

| 产品（开发商/市场） | 卖什么产品、什么价格 | 货币是什么、特殊经济设计 | 如何营销获客 | 关键商业化数据（时间/口径） |
|---|---|---|---|---|
| **Tipsy**（星河觉醒，中国出海、主攻美国） | 订阅三档 **$4.9 / $14.9 / $44.9 每月**（欧洲 €5.90/17.90/49.90）；宝石包 $1.49–$699.99；ScenePlay、生图/视频、语音、记忆钉选等 | **红宝石 Ruby**（永久有效，充值/任务获得）+ **蓝宝石 Sapphire**（订阅按月发放、**月底清零**，先扣蓝再扣红）+ 创作者硬币 Coins；单条对话按模型/记忆/长度扣 **6–25 颗宝石**；**无传统卡牌二级市场，强在「月抛币逼持续充值 + 按消耗计量」** | 前期自然流量爆发（2025-08 下载环比 +991%）→ Meta 大规模买量（2026-08 起高峰近千条素材）+ **TikTok 达人带邀请码分佣**（创作者另有约 3% 消费返还）+ 主打轻熟龄女性情绪消费 | 2026-09 海外移动端 IAP **2,500 万美元/月**（美国占比 >50%）；Q3 环比 +245%；ARPPU 约 **$90–100**，付费率约 5%；**一次性充值占内购约 93%，订阅仅约 7%**（Sensor Tower / 白鲸出海等 2026 年 11–12 月口径） |
| **Talkie / 星野**（MiniMax，海外+国内双版本） | Talkie 订阅 $9.99/月、Pro $24.99/月，年付 $95.99–$199.99（首年促销 $49.99）；星野会员 ¥12/32/120；另含看广告换钻 | **Diamonds（钻）**：约 $1.99=180 钻，付费抽卡约 $2/次；**星钻**：6 元=600 钻（1 钻=¥0.01）；抽卡解锁星念卡（约 200 星钻/张）；**独有「卡牌 1–10000 星钻挂牌二次交易 + 打榜排行」**；星野创作者订阅分成约三成 | 海外靠 TikTok/IG/YouTube Shorts **素人 UGC 病毒传播**（自然下载约 83%）+ 少量 Meta 买量与动漫 IP 联动；国内靠抖音/小红书种草 + 许愿池/打榜社区运营；星野「星守望计划」激励创作者 | 2025 前 9 个月 Talkie/星野合计收入 **1,875 万美元**（MiniMax 招股书，同比 +39%），其中**广告约 1,119 万美元（59.7%）**、订阅+内购约 $756.2 万；平均 MAU 约 2,005 万，付费率约 6.9% |
| **PolyBuzz**（作业帮旗下 Cloud Whale，中国出海） | 订阅三档 **Basic $9.90 / Premium $19.90 / Ultimate $29.90 每月**（年付 $99/199/299），另有 $4.99 周卡与 Bond Pass 单角色权益；Live Photo 100 币、Live Video 400 币 | **Coins（金币，消耗型）** + **Opals / Sovereign Diamonds（高阶币）**；**最大特点是付费墙卡在「长期记忆」上**（高档位/Bond Pass 才解锁永久记忆）；按次计费**非抽卡、无 gacha**；创作者可得钻石分成（满额提现 + 周榜） | **IAA 广告变现 + IAP 内购双轮**：免费层强广告拉留存；买量集中于 Meta（约 59.7%）、TikTok/Pangle（约 26.2%）；**知名动漫/明星 IP 角色引流**（五条悟、BlackPink 等）+ 巴西/拉美本地化（巴西 DAU 一度品类第一）+ 2,000 万 UGC 角色库 | 月收入从 2025-11 约 $227 万增至 **2026-09 约 $500 万/月 IAP**（Z Finance 估算；2026-10 近 30 天口径约 $320 万）；MAU 约 1,200–1,500 万，累计下载约 6,000 万；代币消耗类收入占内购约 40% |
| **猫箱**（字节跳动 Flow，中国国内） | 连续包月 **¥25**、月卡 ¥30、季卡 ¥78、周卡 ¥15；小说单章、朋友圈/日记解锁、专属剧情与装扮 | **猫粮**：**1 元 = 100 猫粮**；每天仅少量免费消息，超出后 **2 猫粮/条（≈2 分钱）**、付费小说约 98 猫粮（≈0.98 元）；支持看广告赚猫粮；**无公开抽卡保底，走「把关系进展拆成几分钱小额高频付费」路线** | 背靠**抖音/字节生态算法导流**（承接豆包智能体调整后迁移用户）+ AIGC 短剧/剧情二创 + 小红书女性向种草 + 「造梦计划」现金奖池激励 UGC 创作者；核心客群为年轻女性 | **2026 Q1 中国 iOS 生成式 AI 应用收入榜第一**；iOS 累计内购超 **2,200 万美元**（约 ¥1.5 亿，仅 iOS 口径、不含安卓与广告）；MAU 多在 100–200 万量级但单 MAU iOS 变现效率约为即梦 AI 的 5 倍 |
| **Replika**（Luka Inc.，美国，情感陪伴鼻祖） | Pro 订阅约 $7.99–$14.99/月、$49.99–$69.99/年；Ultra 约 $79.99/年；Platinum 约 $89.99/年（终身 $299.99 已于 2025 年中下架）；语音/AR/视频为高档或额外付费点 | **Coins（免费获得，靠升级/签到/任务）** + **Gems（付费购买，$0.99–$19.99/包）**，Gems 可兑换 Coins；用于服装外观、性格特质、房间家具装饰与关系权益；**无抽卡、无创作者分成，把付费墙卡在「恋爱关系与亲密功能」上** | 靠「复活亡友」创始人故事与主流媒体口碑起家；Reddit/Facebook 深度社群与长期用户自传播；以**长期关系记忆、纪念日仪式感**做留存，买量依赖度低于出海竞品 | 累计注册约 **4,200 万**、MAU 约 200 万；年收入估算区间 **$14M ARR（2024 中）至 $24–30M（2025 第三方估算）**——官方不披露财报，ARR、第三方商店流水与月流水推算口径差异较大，故并列标注区间 |

**横向一句话结论**：同样是「卖情绪与陪伴」，5 家跑出了 5 条不同变现路线——Tipsy 靠**月抛蓝宝石+按消息计量消耗**把 ARPPU 拉到百美元级；Talkie/星野靠**抽卡+卡牌二级交易+打榜**做游戏化经济、且广告收入占大头；PolyBuzz 把付费墙卡在**长期记忆**并用创作者钻石分成做供给；猫箱用 **2 分钱/条**的小额高频把国内单用户变现效率做到极致；Replika 则坚持**订阅解锁亲密关系 + 免费/付费双币外观**的经典情感订阅制。子代理们不仅查到了各家的会员价，更挖出了「月底清零」「二级交易」「付费墙卡记忆」「2 分钱单价」「免费币/付费币分工」这些表层榜单看不到的独特机制。

---

## 六、机制自检与复现方式

### 6.1 离线自检（6 组断言全部 PASS）

运行 `python -u main.py --selfcheck`（结果存于 `outputs/selfcheck_result.json` 与 `outputs/selfcheck_report.md`）：

| 自检项 | 结果 | 实测证据 |
|---|---|---|
| 1. 主模型拆任务并并行派多个子代理 | PASS | 派 3 个子代理，最大并行 3，各自耗时之和 7.54s vs 并行跨度 2.59s |
| 2. 后台派发不阻塞，主代理立即调别的工具 | PASS | 后台 `subagent` 接口 0ms 返回；主代理在最早子代理完成前已自行完成其他工具调用 |
| 3. 上下文隔离：脏活留子代理，只回结论 | PASS | 子代理吸收 8,837 字原文，仅回传 964 字结论（压缩 9.17x） |
| 4. `max_depth=1` 只派一轮 + 子代理权限限制 | PASS | 子代理 Schema 不含 `subagent`；强行用子代理 provider 调 `subagent` **3/3 次返回 `forbidden`**，子代理总数保持 3→3；越权调 `memory_write` 3/3 次被拒 |
| 5. 基础工具链可用 | PASS | 计算、本地资料检索、知识图谱、记忆读写检索均返回正常 |
| 6. 收尾守卫 auto-drain | PASS | 主模型故意不收后台子代理直接回答时，Harness 自动回收结果并要求整合（`auto_drains=1`） |

### 6.2 真模型复现说明

配置环境变量（或在作业目录外放本地配置文件）：

```bash
export LLM_API_KEY="你的密钥"                 # 支持 sk- 开头的 DeepSeek Key
export LLM_BASE_URL="https://api.deepseek.com"
export LLM_MODEL="deepseek-v4-pro"
# 若模型思考过长导致单次生成慢，可选：
# export LLM_DISABLE_THINKING=1

cd subagent_harness
python -u main.py --general --max-concurrency 5 --max-depth 1 "请找到当前商业化比较成熟的全球top5海内外AI虚拟人APP，并用多个subagent并行分析各自的产品、虚拟货币和营销机制"
```

> 注意：`LLM_MODEL` 请填你 Key 在 `/models` 接口下实际可用的模型名；`max_tokens` 默认设为 8192，避免推理模型思考 token 吃光额度导致 JSON 截断（本次 `bad_json` 属于模型偶发语法漏字，Harness 已通过工具报错回填机制兜住）。真模型运行结果会独立写入 `outputs/real_task_report.md`、`outputs/real_task_trajectory.json`，不覆盖离线自检产物。

### 6.3 本作业核心文件与产出

- `agent_loop.py`：主/子共用的异步 ReAct 循环（消息序列拼装、并发工具执行、`tool_call_id` 回填、`bad_json` 容错、auto-drain、步数耗尽强制收尾）。
- `subagent.py`：`subagent` / `collect_subagent` 工具 Schema 与生命周期管理、`asyncio.create_task` 后台派发、`Semaphore` 并发配额、深度与权限双重控制、auto-drain 支持接口。
- `base_tools.py`：基础工具（`web_search`、计算、检索等）与工具白名单过滤执行器。
- `llm_client.py`：纯标准库 `urllib` 实现的 OpenAI 兼容 Function Calling 客户端（超时重试、多轮消息与工具参数透传）。
- `main.py`：命令行入口、`--general` / `--selfcheck` 模式、轨迹与报告落盘。
- `outputs/real_task.log`：本次真模型运行的逐步时间戳日志（主 Agent 与子代理交错打印，可直接查看并发过程）。
- `outputs/real_task_trajectory.json`：完整轨迹（主 Agent 每轮工具与原文回填、每个子代理的时间戳/排队/搜索步骤/吸收与回传字符/prompt 全文）。
- `outputs/real_task_report.md`：首轮真模型直接生成的 6,254 字完整报告（含原始 6 家对比与来源链接）。
- `outputs/top5_tipsy_report.md`：按最终确认名单（**Tipsy 替换 Character.AI**）生成的正选 Top5 完整报告（正文 + 子代理原始结论附录）。
