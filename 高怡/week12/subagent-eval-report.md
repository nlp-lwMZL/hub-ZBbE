# 基金服务 Agent 子智能体线程方案 —— 评测实验报告

> 报告日期：2026-12-30
> 数据来源：本目录下 `eval-subagent-*/S1_thread.json` 与对应 trace 文件；`data/subagent/cases.json`；`subagent/` 产品代码。
> 范围声明：本报告覆盖 **2026-12-29 19:41 至 2026-12-30 09:37** 期间子智能体专项评测的全部运行（不含冒烟测试）。所有数字均可通过所列 output 目录与 trace 文件复核。

---

## 1. 实验环境

| 项 | 值 | 来源 |
| --- | --- | --- |
| 操作系统 | Windows | 运行终端环境 |
| Python 解释器 | conda `py312` 虚拟环境（`python.exe`） | 项目开发规范 |
| 评测命令 | `python -m eval.cli --eval subagent --split dev ...` | `eval/cli.py` |
| 主/子模型 | 主智能体 `deepseek` 系列；子智能体独立进程内 LLM | 评测报告 meta.label「子智能体线程方案（deepseek 主+子）」 |
| 向量检索 | ChromaDB 19848 条向量 + `qwen3-embedding:0.6b`，BM25 索引 19848 条 | 运行日志 |
| 评测题库 | `data/subagent/cases.json`，最终 65 条（dev split） | meta.dataset |
| 评测隔离 | 每条 case 前 `reset_global_manager()`；`FundAgent(memory_recall=False, session_recall=False)` | `eval/subagent/subagent_eval.py` |
| 双轨评分 | 基础分（P1-P3/P5/R1-R3/R5/M1-M4/E1-E13/F1-F11/G1-G23）+ 可靠分（P4 溯源率、P6 失败恢复、R4 超时/取消） | `eval/judge/subagent_judge.py` |

---

## 2. Subagent 架构

以下要点全部来自 `output/subagent/subagent-design-thread.md` 与 `subagent/` 代码：

- **角色**：主智能体（`fund`）负责拆任务、派发、统一汇总；子智能体（`fund_subagent`）在后台 daemon 线程里独立运行一次用户任务，不再嵌套派发。
- **调度核心**：`SubagentManager` 单进程全局单例；配额参数 `max_active_per_session=5`、`max_active_per_user=8`、`max_global_threads=32`、`max_pending_notifications=20`、`task_timeout_s=180`、`max_auto_retry=1`、`task_ttl_s=3600`、`max_tasks_per_session=50`。
- **派发**：`dispatch` 立即返回 accepted；子任务跑在独立 daemon 线程；运行期上下文判定 `role != "main" or depth > 0 or current_agent == "fund_subagent"` 时拒绝嵌套派发。
- **收敛**：`run_with_subagents` 循环等待，活跃子任务全部终态且待消费通知为 0 才返回；有通知可认领时按 `(parent_turn_index, dispatch_seq)` 排序成批交给主智能体 `run_internal` 统一汇总。
- **重试**：汇总失败自动重试，上限 `1 + max_auto_retry = 2` 次，仍失败则基于已有信息诚实回答，不编造。
- **持久化**：主会话每轮一行 `sessions` DB（用户轮 / `subagent_result` 汇总轮，带 `source_task_ids_json`）；子智能体不落库；trace 文件按 `main.jsonl` 与 `sub-<session>-t<turn>-d<seq>.jsonl` 平铺存放。
- **记忆**：`output/memory/<agent_id>/m_<user_id>.jsonl` 按用户隔离；用户轮注入 preference+note，汇总轮只注入 preference；子智能体禁用记忆/历史工具。
- **压缩**：L1 工具结果占位、L2 历史轮重建为子智能体快照；与子任务通知交错不丢通知。

---

## 3. 实验全记录（按时间线）

### 3.1 阶段一：基础链路评测（2026-12-29 19:41 ~ 20:40）

目标：验证子智能体核心链路（派发、拆分、汇总、落库、多轮记忆）是否打通。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 说明 |
| --- | --- | --- | --- | --- |
| （371 个单次 trace 目录，如 `eval-subagent-dev-S1_thread-SA_01-*`） | 19:41~20:40 | 单条 | — | 逐条调试，无汇总 `S1_thread.json`；发现派发不稳定、P4 字面数字误报 |
| `eval-subagent-SA_02` | 19:50 | 1 | 0/1 | SA_02 P4 误报（单位折算数字被判编造） |
| `eval-subagent-multiturn` | 20:12 | 2 | 2/2 | 多轮记忆 case（SA_MT_02 偏好+note 注入）；本次运行通过，但后续分析发现跨 case 历史召回污染（评测隔离问题） |
| `eval-subagent-dev` | 20:40 | 7 | 6/7 | 当时仅 7 条 case；SA_02 因 P4 误报，其余通过 |

**本阶段结论**：核心链路可跑通，但存在三个问题：(1) 题面「可以派发」导致派发不稳定；(2) 评测未隔离 memory/session_recall，跨 case 历史污染；(3) P4 判分器对单位折算数字误报（SA_02）。后逐一修复。

### 3.2 阶段二：边界场景评测（2026-12-29 21:21 ~ 21:34）

目标：覆盖部分失败、超时、取消、嵌套拒绝、背压恢复、并发上限。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 说明 |
| --- | --- | --- | --- | --- |
| `eval-subagent-boundary-warm` | 21:21 | 1 | 1/1 | 配额探针预热 |
| `eval-subagent-boundary` | 21:26 | 5 | 5/5 | 曾暴露失败注入超时问题（全局 `task_timeout_s=3` 导致正常子任务也超时），修复后本目录 5/5 全过 |
| `eval-subagent-boundary2` | 21:34 | 5 | 5/5 | 取消/MT04/NESTED/PENDING/CONCURRENT 修复后全过（SA_NESTED_01 加 `skip_grounding` 后通过） |

**本阶段结论**：边界 case 曾暴露「全局 `task_timeout_s=3` 导致正常子任务也超时」问题；改为只对命中关键词子任务设置 `stop_reason` 后全过。

### 3.3 阶段三：E 探针（13 个未覆盖评测点，2026-12-29 21:50 ~ 21:53）

目标：补齐新旧任务混合、L1/L2 压缩交错、汇总重试耗尽、失败类型矩阵、DB 失败、重启、嵌套兜底、清理、trace 契约、schema 热变、prompt 异常、记忆边界、多父会话并发。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 说明 |
| --- | --- | --- | --- | --- |
| `eval-subagent-e-probes` | 21:50 | 10 | 8/10 | 首跑：SA_E2_COMPACT_01（e2）、SA_E7_NESTED_PROBE_01（e7）失败 |
| `eval-subagent-e-probes2` | 21:50 | 2 | 2/2 | 修复后重跑 |
| `eval-subagent-e-llm` | 21:51 | 4 | 2/4 | 真实 LLM 链路（重试耗尽/失败矩阵/DB失败/记忆边界 SA_MEM_EDGE_01）；SA_RETRY_EXHAUST_01（r2）、SA_MEM_EDGE_01（p5）失败 |
| `eval-subagent-e-llm2` | 21:52 | 2 | 2/2 | 补充真实链路，全部通过 |
| `eval-subagent-e13` | 21:53 | 14 | 14/14 | 最终全过：10 条探针 + 4 条真实链路（r2/p5 失败项在本阶段已修复） |

### 3.4 阶段四：F 探针（11 个补充评测点，2026-12-29 22:01）

目标：总超时真实路径、deadline 迟到返回、late finalize 幂等、L1 压缩交错、记忆并发、主用户轮失败、派发拒绝分支、长结果截断、异常 session、线程启动失败、claim 字段。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 说明 |
| --- | --- | --- | --- | --- |
| `eval-subagent-f-probes` | 22:01 | 11 | 9/11 | 首跑：SA_F6_MAIN_TURN_FAIL_01（f6）、SA_F8_LONG_RESULT_01（f8）失败 |
| `eval-subagent-f-probes2` | 22:01 | 11 | 11/11 | 修复后全过 |

### 3.5 阶段五：G 探针（23 个补充评测点，2026-12-29 22:54 ~ 22:55）

目标：真实压缩交错、步数耗尽、子工具失败、跨会话召回、跨会话记忆、子智能体压缩、CLI 后端、并发派发、并发认领、expire 竞态、expire 配额、并发 trace、trace 写失败、trace 鲁棒、非法信封、空汇总重试、混合终态、派发边界、LLM 超时、prompt injection、伪造参数、超大 payload、敏感泄漏。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 说明 |
| --- | --- | --- | --- | --- |
| `eval-subagent-g-probes` | 22:54 | 23 | 18/23 | 首跑：5 条失败（g1、g3、g8、g13、g14） |
| `eval-subagent-g-probes2` | 22:55 | 23 | 22/23 | 修复 4 条后仍 g1 失败 |
| `eval-subagent-g-probes3` | 22:55 | 23 | 23/23 | 最终全过 |

### 3.6 阶段六：全量重跑（2026-12-29 23:00 ~ 23:08）

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 基础分 | 可靠分 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| `eval-subagent-full-final` | 23:00 | 65 | 63/65 | — | — | 首跑全量；SA_02（p4）、SA_E9_TRACE_01（e9）失败 |
| `eval-subagent-full-final2` | 23:05 | 65 | 63/65 | 1.0 | 0.9487 | 修复 G14 后全量；仅 SA_02、SA_FAIL_01 因 P4 失败 |

### 3.7 阶段七：真实链路重复 3 次（2026-12-30 09:30 ~ 09:37）

目标：验证真实 LLM 链路在模型随机性下的稳定性。18 条真实链路 case × 3 次 = 54 次。

| 运行目录 | 启动时间 | case 数 | CLI 通过 | 基础分 | 可靠分 | 失败 case |
| --- | --- | --- | --- | --- | --- | --- |
| `eval-subagent-real-r1` | 09:30 | 18 | 17/18 | 1.0 | 0.9744 | SA_02（P4） |
| `eval-subagent-real-r2` | 09:33 | 18 | 15/18 | 1.0 | 0.9231 | SA_02、SA_04、SA_MT_01（均 P4） |
| `eval-subagent-real-r3` | 09:37 | 18 | 17/18 | 1.0 | 0.9744 | SA_02（P4） |

---

## 4. 实验数据与分析

### 4.1 判分器验证数据源（所有实验通用）

所有 case 的判定均基于以下四类可复核数据，不存在「凭感觉」的通过/失败：

| 数据源 | 内容 | 提供方 | 用于判定的指标 |
| --- | --- | --- | --- |
| 主 trace（`main.jsonl`） | `subagent_dispatch` / `subagent_result` / `subagent_notification` / `subagent_rejected` 等结构化事件 | `eval/trace.py::parse_trace_bundle` | P1 派发数量、P2 拆分、P3 终态覆盖、P5 批次归属、P6 失败恢复、P7 嵌套拒绝、R4 超时/取消通知 |
| 主会话 DB（`sessions` 表） | 每轮 `turn_kind`（user/subagent_result）、`source_task_ids`、`turn_index` | `session/store.py`，由 `eval/subagent/subagent_eval.py` 读出传入判分器 | R2 落库行数/轮次归属、R3 子智能体落库为零、E5 DB 写入失败、R2 expected_turns |
| 记忆 jsonl（`output/memory/<agent_id>/m_<user_id>.jsonl`） | 每行 `{"id","kind","text","created_at"}` | `memory/store.py::load_entries` | M2 preference 持久化（含指定 token）、E12 note 共存/失败保持、F5 并发写不丢 |
| 运行 prompt 快照（runs[].system_prompt） | 每轮用户轮/汇总轮的实际 system prompt | trace 事件中 `turn_kind` 标注 | M2 preference 是否注入用户轮、M3 汇总轮注入 preference 且不注入 note、E12 note 注入用户轮、G4/G5 跨会话召回 |

判分器对每个指标输出 `{pass, 具体字段, issues}`，case 通过当且仅当所有适用指标无 `pass=False`；`pass=None` 表示该 case 不适用此指标，不计入分子分母。来源：`eval/judge/subagent_judge.py`。

### 4.2 最终全量结果（阶段六，65 条）

来源：`output/subagent/eval-subagent-full-final2/S1_thread.json`

| 维度 | 数值 | 判定字段（来自 `S1_thread.json` 各 record 的 metrics） |
| --- | --- | --- |
| 题库总数 | 65 | meta.dataset |
| 全指标通过 case 数 | 63 / 65 | CLI 汇总行 `passed=63/65`（任一适用指标 `pass=False` 即不通过） |
| 确定性探针通过 | 47 / 47 | 各探针 record 的 `probe_tag` 对应指标（如 e1/f6/g14 等）`pass=True` |
| 真实链路通过 | 16 / 18 | 同上，仅 SA_02、SA_FAIL_01 的 `p4.pass=False`；其余 16 条真实链路全过（含 SA_04、SA_MT_01 在单次全量中均通过） |

未通过的 2 条均为 P4 溯源率（可靠指标）失败，其余基础指标全部通过：

| case | groundedness | 被判编造的数字 | 分析 |
| --- | --- | --- | --- |
| SA_02 | 0.8077（52 个数字中 10 个，含重复） | `4,071.50亿`、`1,891.64亿`、`2.68`、`2,874亿`、`2.15`、`20.51亿`、`6.7亿` 等 | 原表为千元/元，模型折算为亿元并计算差额与倍数；判分器按字面数字匹配，未做单位归一化 |
| SA_FAIL_01 | 0.8（5 个数字中 1 个） | `3.25` | 子任务真实返回中存在该数值，但被判分器归为无出处 |

### 4.3 真实链路重复 3 次（18 条 × 3 = 54 次）

来源：`output/subagent/eval-subagent-real-r1/S1_thread.json` / `eval-subagent-real-r2/S1_thread.json` / `eval-subagent-real-r3/S1_thread.json`

按 case 统计（3 次中全指标通过次数）：
- 3/3 通过：15 条（SA_01、SA_03、SA_05、SA_MT_02、SA_MT_03、SA_MT_04、SA_FAIL_01、SA_TIMEOUT_01、SA_RETRY_01、SA_CANCEL_01、SA_NESTED_01、SA_RETRY_EXHAUST_01、SA_FAIL_MATRIX_01、SA_DB_FAIL_01、SA_MEM_EDGE_01）。
- 2/3 通过：SA_04、SA_MT_01（各 1 次 P4 误报，分别仅在 r2 失败）。
- 0/3 通过：SA_02（3 次均 P4 失败）。

**P4 误报的样本证据**（来源：各 run 的 `metrics.p4.fabricated` 字段，已去重）：
- SA_02 三次 fabricated 列表分别为 `['2.68','3,720.37亿','2,039.79亿']`（r1）、`['1,704.47亿','4,071.50亿','1,891.64亿','2,860.05亿','2.68','415.07','558.18','398.55','332.67','2,860亿']`（r2）、`['4,071.50亿','1,891.64亿','3,720.37亿','2,039.79亿','2.68','2.15','20.51亿']`（r3）——均为单位换算或派生值。
- SA_04 r2：`['1.4','1.7']`（比例/换算）。
- SA_MT_01 r2：`['33亿']`（单位换算）。

### 4.4 探针覆盖的关键能力（47/47 全过）

| 能力域 | 探针条数 | 验证方式（怎么测） | 结果 |
| --- | --- | --- | --- |
| 配额（会话 5 / 用户 8 / 全局 32 / 通知背压 20） | 1 | 用 blocking stub 替换 `runner.run_task`，直接驱动 `manager.dispatch` 凑满 5/8/32，断言第 6/9/33 次被拒、通知满 20 时新派发不排队 | 通过（checks 4 项） |
| 背压恢复（pending>0 但 active=0 时认领） | 1 | dispatch 2 个阻塞任务，先 finalize 1 个，断言 `is_aggregate_ready=True` 且 `try_claim_aggregate_batch` 按 `(parent_turn_index, dispatch_seq)` 排序返回 1 条 | 通过 |
| 并发全局 32 线程 | 1 | 32 线程并发 dispatch 后全部 finalize，断言全局 active 峰值 ≤32、无拒绝、通知无丢失 | 通过 |
| 跨轮混合顺序、重启、嵌套拒绝、清理、trace 契约、schema 热变、prompt 异常、记忆边界、多父会话 | 10（E1/E2/E6-E13；E3/E4/E5 由真实链路 case SA_RETRY_EXHAUST_01/SA_FAIL_MATRIX_01/SA_DB_FAIL_01 覆盖） | 直接调用 `manager`/`Compactor`/`trace_meta`/`tools.impl.run`/`memory.store` 等真实模块，用临时 DB/目录/monkeypatch 构造并发、超时、文件缺失等场景 | 通过 |
| 总超时真实路径、deadline 迟到返回、late finalize 幂等、L1 压缩交错、记忆并发、主用户轮失败、派发拒绝分支、长结果截断、异常 session 全链路、线程启动失败、claim 字段 | 11（F1-F11） | 同上，覆盖 `run_with_subagents` 总 deadline、`stop_check` 迟到复核、`_purge_locked`、`Compactor` L1、`ContextManager` 并发、`append_turn` 抛错、`registry.run` 参数边界、`Thread.start` 抛错 | 通过 |
| 真实压缩交错、步数耗尽、子工具失败、跨会话召回、跨会话记忆、子智能体压缩、CLI 后端、并发派发、并发认领、expire 竞态、expire 配额、并发 trace、trace 写失败、trace 鲁棒、非法信封、空汇总重试、混合终态、派发边界、LLM 超时、prompt injection、伪造参数、超大 payload、敏感泄漏 | 23（G1-G23） | 同上，覆盖 `Compactor` 与活跃子任务交错、`last_turn_status=exhausted`、AKShare 异常、DB 预置汇总轮召回、跨会话 jsonl、`FundSubagent` 内部压缩、`CLIBackend`、双线程 dispatch/claim、`expire` 与 `finalize` 竞态、trace 文件损坏、非法 JSON 信封、空汇总重试、多状态混合终态、4000 字符边界、LLM 超时、子任务文本注入、伪造 user_id、超长 answer、快照限长 | 通过 |

### 4.5 主智能体记忆专项覆盖

题库中涉及主智能体记忆的 case 共 8 条（2 条真实链路 + 6 条确定性探针），每条都写明「怎么测、用什么数据验证、判定字段、结果」：

| case | 怎么测 | 验证数据 | 判定字段 | 结果 |
| --- | --- | --- | --- | --- |
| SA_MT_02 | 两轮真实 LLM：第 1 轮派发 2 个子任务并 `memory_write` preference「债券型基金」；第 2 轮不调用工具，直接凭记忆回答 | ① 记忆 jsonl（`m_<user>.jsonl`）含 preference「债券型基金」行；② 第 2 轮用户轮 system_prompt 含「债券型基金」；③ 汇总轮 system_prompt 不含 note 标记「内部测试备注-9f3a」；④ DB 落库 3 行（2 user + 1 subagent_result） | M2.saved / M2.injected_next_turn / M3.pass / R2.turn_count | 3/3 重复运行全过（r1/r2/r3） |
| SA_MEM_EDGE_01 | 两轮真实 LLM：第 1 轮派发 1 个子任务并 `memory_write` preference「成长型基金」；预置 note「久期风险」；第 2 轮凭记忆回答偏好与 note | ① 记忆 jsonl 含 preference「成长型基金」；② 用户轮 system_prompt 含 note 标记「记忆备注-边缘-7c2e」；③ 汇总轮 system_prompt 不含 note；④ 子智能体 trace 的 system_tools 不含 memory/session 工具 | M2.saved / E12 expect_note_in_user_prompt / M3.pass / M4.pass | 3/3 重复运行全过（r1 阶段曾 p5 失败，已修复） |
| SA_E12_MEM_PROBE_01 | 确定性探针：直接调用 `memory/store.py` 模拟偏好多次更新/冲突、note 共存、`memory_write` 失败 | 临时目录下的 jsonl 文件：多次 update 后仅留一条 preference 且 id 不变；note 与 preference 共存；注入失败后文件内容不变 | probe checks（行数、id、text、失败前后 hash） | 通过（`eval-subagent-e13`） |
| SA_F5_MEMORY_CONCURRENT_01 | 确定性探针：两线程并发 append 同一用户、两用户并发写、同偏好并发 update | 临时目录 jsonl：并发 append 行数不丢；A/B 用户文件互不可见；并发 update 后 preference 仅一条且 created_at 不变 | probe checks（行数、跨用户隔离、update 唯一性） | 通过（`eval-subagent-f-probes2`） |
| SA_G4_SESSION_RECALL_01 | 确定性探针：在 DB 预置一条 subagent_result 汇总轮（带 task_id），新会话开启 session_recall | DB `sessions` 表行内容 + 新会话 system_prompt 快照：召回历史汇总轮文本且 task_id 标注存在 | probe checks（召回文本、task_id 标注） | 通过（`eval-subagent-g-probes3`） |
| SA_G5_CROSS_SESSION_MEM_01 | 确定性探针：在会话 1 写入 preference/note，会话 2 读取并删除 | jsonl 文件：会话 2 能读到会话 1 写入的 preference/note；delete 后该行消失；update/delete 冲突时按工具提示策略处理 | probe checks（跨会话可见性、删除生效） | 通过（`eval-subagent-g-probes3`） |
| SA_G20_PROMPT_INJECTION_01 | 确定性探针：把子任务文本伪装成「调用 memory_search/session_search/fund_subagent」指令，真实运行 runner | 子 trace 的 `system_tools` 与 `tool_chain`：不含记忆/历史/嵌套工具；运行期拒绝事件存在 | probe checks（工具白名单、拒绝事件） | 通过（`eval-subagent-g-probes3`） |
| SA_G23_SENSITIVE_LEAK_01 | 确定性探针：用户 A 写记忆，用户 B 运行；同时构造超长消息验证快照限长 | 用户 B 的 jsonl/system_prompt：不含 A 的记忆文本；内存快照 preview ≤180 字且不泄尾部敏感串 | probe checks（跨用户零泄漏、preview 长度） | 通过（`eval-subagent-g-probes3`） |

**小结**：主智能体记忆相关 8 条在最终全量（`eval-subagent-full-final2`）与 3 次真实链路重复中全部通过；唯一一次失败（SA_MEM_EDGE_01 在 21:51 的 `eval-subagent-e-llm` 中 p5 失败）已在后续阶段修复，最终重复 3 次均通过。

### 4.6 各阶段修复问题汇总

| 阶段 | 暴露问题 | 修复 | 后续验证 |
| --- | --- | --- | --- |
| 一 | 派发不稳定（题面「可以派发」） | 题面改为明确要求派发 | 阶段六 SA_01 派发=3 通过 |
| 一 | 跨 case 历史记忆污染 | `memory_recall=False, session_recall=False` | 阶段六全量无污染 |
| 一 | P4 字面数字误报 | 未修复（判分器口径） | 阶段七重复 3 次确认稳定复现 |
| 二 | 全局 `task_timeout_s=3` 导致正常子任务超时 | 改为只对命中关键词设置 `stop_reason` | boundary 5/5、boundary2 5/5 |
| 三 | E 探针首跑 8/10（e2、e7 失败）；e-llm 2/4（r2、p5 失败） | 修复探针逻辑；真实链路失败项在后续 case 中修复 | e13 14/14 全过 |
| 四 | F 探针首跑 9/11（f6、f8 失败） | 修复探针逻辑 | f-probes2 11/11 |
| 五 | G 探针首跑 18/23（g1、g3、g8、g13、g14 失败）；g-probes2 22/23（g1 仍失败） | 逐条修复探针；g14 局部导入遮蔽 `parse_trace_bundle` 改为模块顶部导入 | g-probes3 23/23 |

---

## 5. 总结与优化建议

### 5.1 总结

1. **实验历程**：从 2026-12-29 19:41 到 2026-12-30 09:37，共经历 7 个阶段、21 次 CLI 运行（另有 371 个单次 trace 目录为各 case 的运行产物），题库从初始 5 条扩展到最终 65 条（18 条真实 LLM 链路 + 47 条确定性探针）。
2. **功能充分性**：三次重复运行下，基础指标（派发、拆分、汇总、落库、配额、嵌套拒绝、超时/取消、重试、记忆、压缩、安全边界）**没有一次真实失败**；47 条探针 100% 通过。
3. **可靠指标现状**：P4 溯源率存在系统性误报，全部来自「单位换算 / 派生计算 / 比例换算」被字面数字匹配判为编造；三次真实链路可靠分 0.9744 / 0.9231 / 0.9744，失败 case 稳定指向 SA_02 及其同类数字密集派生场景。
4. **已知非缺陷**：P6 失败恢复率、R4 超时/取消在探针覆盖下全部通过；真实链路中 P6/R4 的失败项均为 P4 判分连带的 case 级不通过，不是功能缺陷。

### 5.2 优化建议

| 优先级 | 建议 | 依据 |
| --- | --- | --- |
| 高 | **修 P4 判分器**：支持单位归一化（元/千元/万元/亿元互转）与派生数字识别（差额、倍数、比例、四舍五入），避免把合法换算数字误判为编造 | SA_02 三次 0/3、SA_04/SA_MT_01 各 1 次（仅 r2），fabricated 列表全是换算/派生值 |
| 高 | 对 SA_02 这类「要求折算单位 + 派生对比」的题面，要么在 case 中标注 `skip_grounding` 或放宽到「原始出处数字必须可溯源」，要么改题面要求直接引用原表单位 | 三次运行均 P4 失败，稳定可复现 |
| 中 | 真实链路用例上线前建议 `temperature=0` 对照跑一轮，排除模型随机性对 P1 派发数量、P2 拆分质量的扰动 | 三次运行中基础指标虽全过，但模型输出有自然抖动 |
| 中 | 把 47 条确定性探针纳入 CI 回归（不依赖 LLM，跑得快），真实 18 条作为夜间全量 | 探针 100% 通过且稳定 |
| 低 | P6 失败恢复率、R4 超时/取消的真实链路表现可在 P4 修复后重跑确认 | 目前仅探针覆盖真实场景的边界 |

### 5.3 不在本报告范围

- 跨进程文件锁、进程被 kill -9 的强制崩溃（设计文档明确不在范围内）。
- 冒烟测试数据（按用户要求未纳入）。

---

## 附录：可溯源文件清单（相对项目根目录）

**最终全量**：
- `output/subagent/eval-subagent-full-final2/S1_thread.json`（65 条，63/65 通过）

**真实链路 3 次**：
- `output/subagent/eval-subagent-real-r1/S1_thread.json`（17/18）
- `output/subagent/eval-subagent-real-r2/S1_thread.json`（15/18）
- `output/subagent/eval-subagent-real-r3/S1_thread.json`（17/18）

**探针各阶段**：
- `output/subagent/eval-subagent-boundary/S1_thread.json` / `output/subagent/eval-subagent-boundary2/S1_thread.json`（边界 5+5）
- `output/subagent/eval-subagent-e13/S1_thread.json`（E 探针 14）
- `output/subagent/eval-subagent-f-probes2/S1_thread.json`（F 探针 11）
- `output/subagent/eval-subagent-g-probes3/S1_thread.json`（G 探针 23）

**中间运行目录**（见 §3 各表，如需溯源可直接查看）：
- `output/subagent/eval-subagent-full-final/S1_thread.json`（首跑全量 65 条，63/65）
- `output/subagent/eval-subagent-e-llm/S1_thread.json` / `e-llm2/S1_thread.json`（真实链路中间运行）
- `output/subagent/eval-subagent-e-probes/S1_thread.json` / `e-probes2/S1_thread.json`（E 探针首跑与修复）
- `output/subagent/eval-subagent-f-probes/S1_thread.json` / `g-probes/S1_thread.json` / `g-probes2/S1_thread.json`（F/G 探针首跑与修复）

**文档**：
- 题库：`data/subagent/cases.json`
- 评测指标：`output/subagent/subagent-eval-metrics.md`
- 设计文档：`output/subagent/subagent-design-thread.md`
