# Fund Agent 子智能体评测指标设计文档

> 关联文档：[subagent-design-thread.md](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/output/subagent/subagent-design-thread.md)
> 范围：仅覆盖 **CLI/评测（headless）链路**，不涉及 UI、`service/`、`ChatRuntime`、内存子会话注册表、`/api/*`。
> **本评测优先于普通工具评测**：普通 L1-L4 工具评测（`eval/main.py`）只做回归验证，不以拒答/工具结果作为本评测焦点。
> 评测入口：`eval/subagent/subagent_eval.py`（`python -m eval.cli --eval subagent`）→ `subagent/headless.py::run_with_subagents(agent, query)`；
> 题库：`data/subagent/cases.json`；判分器：`eval/judge/subagent_judge.py`（纯规则、与 Agent 解耦，输入为 trace 解析结果 + 主会话 DB 行）。
> 结果输出：`output/subagent/<split>/<run_id>/S1_thread.json/.md`；trace 落 `output/subagent/eval-subagent-<split>-<exp>-<case>-<run_id>/main.jsonl`（子 trace `sub-*.jsonl` 同目录）。

---

## 0. 阅读指引

- 每个指标条目统一给出：**含义 / 评测什么业务 / 输入字段（trace 或 DB）/ 计算口径 / 通过·失败条件 / 权重归属（基础分 or 可靠分）**。
- 所有指标的判分输入是 trace（主 trace `main.jsonl` + 同目录子 trace `sub-*.jsonl`），由 `eval/trace.py::parse_trace` / `parse_trace_bundle` 归一化；**不启动 service、不读 UI 内存**。
- 指标分四个维度：**过程指标 P1-P8**（主/子智能体行为质量）、**结果指标 R1-R6**（最终答复与落库正确性）、**记忆指标 M1-M4**（多轮场景下的历史连续性/偏好记忆/汇总轮记忆口径/子智能体隔离）与 **深化评测点 E1-E13**（并发时排序门控/压缩交错/重试上限/失败类型矩阵/DB 异常/重启恢复/运行期拒绝/清理/Trace 契约/配置热变化/提示词异常/记忆边界/多父会话并发，见 §3.7）以及 **补充评测点 F1-F11**（真实总超时/deadline 迟到返回/强制终结幂等/L1 压缩交错/记忆并发隔离/主轮失败清理/参数拒绝分支/长结果截断/异常 session 全链路/线程启动回滚/claim 回滚字段，见 §3.8）和 **完备性补充评测点 G1-G23**（压缩交错/步数耗尽/内部异常/跨会话召回与记忆/子压缩/CLI 后端/并发派发认领/竞态与配额/trace 隔离健壮/非法信封/空汇总重试/混合终态/4000 边界/LLM 异常/注入与越权/大 payload/敏感隔离，见 §3.9）。沿用项目既定双轨口径：**基础分**（P1,P2,P3,P5,P7,P8,R1,R2,R3,R5,R6,M1,M2,M3,M4,E1-E13,F1-F11,G1-G23）与 **可靠分**（P4,P6,R4），不合并为单一总分（详见第 5 节）。

---

## 1. 评测输入契约（trace 解析产物，判分器实际可用字段）

### 1.1 主 trace（`parse_trace(main)` 返回 dict 的键）

| 键 | 类型 | 来源事件 | 说明 |
| --- | --- | --- | --- |
| `answer` / `answer_or_error` | str | `final` | 多个取最后一次（headless 汇总后那次生效） |
| `tool_chain` | list[dict] | `tool_call` + `tool_return` | 每条含 `tool`/`args`/`status`/`error_type`/`content` |
| `subagent_events` | list[dict] | `subagent_dispatch`/`subagent_result`/`subagent_notification` | 含 `type`/`step`/`payload` |
| `subagent_rejected` | list[dict] | `subagent_rejected` | `subagent` 工具被拒（配额/参数等）的结构化 payload：`error_type`/`content` |
| `summary_tool_calls` | list[str] | `tool_call`（仅 `turn_kind=="subagent_result"` 轮） | 汇总轮段内的工具名列表（P7 工具隔离判分用） |
| `final_turn_kind` / `final_source_task_ids` / `final_elapsed_ms` | — | `final` | 最后一次 final 的轮次类型、来源 task_ids 与耗时 |
| `errors` | list[dict] | `error`/`turn_failed` | LLM 失败/超时/空回答 |
| `trace_metadata` | dict | `system` | `agent_id`/`agent_role`/`depth`/`task_id`/`parent_turn_index`/`tools`/`turn_kind` 等 |
| `runs` | list[dict] | `system`+`user`+`tool_call`+`final` | 多轮评测按 system 事件切分每次 run：`turn_kind`/`parent_turn_index`/`system_prompt`/`memory`/`session`/`tools`/`user_input`/`tool_calls`/`dispatch_calls`/`answer`/`status`/`source_task_ids` |
| `memory_summary` / `session_summary` / `system_tools` | dict/list | `system` | 最后一次 system 事件的记忆摘要 / 会话摘要 / 绑定工具列表（M4 隔离判分用） |

### 1.2 bundle（`parse_trace_bundle` 附加字段）

| 键 | 类型 | 说明 |
| --- | --- | --- |
| `subagents` | list[dict] | 每个含 `task_id`/`parent_turn_index`/`dispatch_seq`/`status`/`answer`/`tool_chain`/`errors` |
| `rounds` | list[dict] | 按 `parent_turn_index` 分组（每项 `{"parent_turn_index", "tasks"}`） |
| `by_task` | dict | `task_id → subagent dict` |

### 1.3 `subagent_result` / `subagent_notification` 事件 `payload` 实际字段（判分关键）

```
# subagent_result（headless._record_summary_trace 写入；每 attempt 一条）
payload = {
  "task_ids": ["task_xxx", ...],      # 本批次被汇总的任务
  "handled_turn_index": int,          # 汇总发生的轮
  "attempt": 1,                       # 第几次汇总尝试（1/2）
  "status": "ok",                     # 汇总本轮成功="ok"，否则为最后状态/error
  "answer": "...",                    # 本次汇总尝试的答复
}

# subagent_notification（manager 通知投影；每个终态任务一条）
payload = {
  "task_id": "task_xxx",
  "parent_turn_index": int,           # 派发轮
  "handled_turn_index": int,          # 处理轮
  "attempt": 1, "status": "succeeded",  # succeeded / failed / timeout / cancelled
  "error_type": null,
  "envelope_status": "Success", "envelope_error_type": null,
  "elapsed_s": 12.3, "child_trace_file": "...",
}
```

> `subagent_result` 的成功判定为 `payload["status"] == "ok"`（没有 `ok` 布尔字段）；
> `parent_turn_index` 在 `subagent_notification` / `subagent_dispatch` 上，不在 `subagent_result` 上。

### 1.4 DB 表 `session_turns` 结构（R2/R3 断言用，与 session/store.py L60-74 对齐）

| 列 | 类型 | 说明 |
| --- | --- | --- |
| `session_id` / `turn_index` / `user_id` / `agent_id` | TEXT/INT | 主键之一；UNIQUE(agent_id,user_id,session_id,turn_index) |
| `query` / `answer` | TEXT | 轮次文本 |
| `status` | TEXT | 默认 `'ok'` |
| `turn_kind` | TEXT | 枚举 `user` / `subagent_result`（store.py `TURN_KINDS`） |
| `source_task_ids_json` | TEXT | JSON 数组，如 `["task_xxx"]`；汇总轮填入、用户轮为 `[]` |

---

## 2. 过程指标（行为质量 P1-P8）

### P1 派发触发准确率（Dispatch Precision）

| 项 | 内容 |
| --- | --- |
| **含义** | 主智能体在「确实需要并行/后台任务」时才派发 `subagent`，不该派发时不派发。 |
| **评测什么业务** | R1/R8：主智能体判断何时用后台任务、何时直接回答。 |
| **输入字段** | 主 `tool_chain` 中 `tool=="subagent"` 的条目；case 标注 `expected_dispatch_count`（期望派发数）与 `should_dispatch`（是否应派发 bool）。 |
| **计算口径** | `actual = count(tool_chain where tool=="subagent")`；`precision = actual / expected`。 |
| **通过条件** | case 标 `should_dispatch=true` 时 `actual >= 1` 且 `actual <= expected + 1`（允许多拆一个）；case 标 `should_dispatch=false` 时 `actual == 0`。 |
| **失败条件** | 该派发时 `actual == 0`（漏派发）；不该派发时 `actual >= 1`（误派发）；`actual` 超出期望 +2（过度派发）。 |
| **权重归属** | **基础分** |

### P2 派发任务拆分质量（Task Decomposition Quality）

| 项 | 内容 |
| --- | --- |
| **含义** | 子任务粒度合理：不过粗（导致子智能体步数耗尽）、不过碎（派发过多）。 |
| **评测什么业务** | 主智能体构造 `subagent(task=...)` 任务文本的质量。 |
| **输入字段** | `tool_chain` 中 `subagent` 的 `args["task"]`；case 标注 `expected_subtasks`（期望子任务数）、`expected_failed_subtasks`（允许的预期失败/超时子任务数，边界 case 用，默认 0）；bundle `subagents[i].status` 与 `errors`。 |
| **计算口径** | 两步：①粒度匹配 `len(subagents) == expected_subtasks`；②统计非成功子任务数 `bad_subs`。默认要求 `bad_subs` 为空；当 `expected_failed_subtasks > 0` 时要求 `len(bad_subs) == expected_failed_subtasks`（确认故障注入真实发生且其余子任务成功）。 |
| **通过条件** | ①数量匹配；②`expected_failed_subtasks == 0` 时全部子任务 `status=="succeeded"`；否则非成功子任务数恰等于该值。 |
| **失败条件** | 任一非预期子任务 `status in ("failed","timeout")` 且 `errors` 含 `max_steps_exceeded`；或非成功数不等于 `expected_failed_subtasks`；或派发数比期望多 2 个以上（过碎）。 |
| **权重归属** | **基础分** |

### P3 子任务结果汇总覆盖率（Aggregation Coverage）

| 项 | 内容 |
| --- | --- |
| **含义** | 一次汇总答复覆盖本批次**全部**终态子任务（成功+失败都被提及），不遗漏、不部分答复。 |
| **评测什么业务** | R8/5.4：`aggregate_ready` 门控 + 统一聚合，禁止先到先答/部分答复。 |
| **输入字段** | 主 `subagent_events` 中 `type=="subagent_result"` 的 `payload.task_ids`（多轮时取所有批次并集）；bundle `by_task` 中本会话全部终态任务（`status != "running"`）。 |
| **计算口径** | 取全部 `subagent_result` 的 `task_ids` 并集 `A`；应覆盖的终态任务集合 `B = {task_id for task in by_task.values() if task.status != "running"}`；`coverage = |A ∩ B| / |B|`。 |
| **通过条件** | `coverage == 1.0`（`A == B`）。 |
| **失败条件** | 任一终态 task_id 不在 `A` 中（遗漏），或 `A` 含尚未终态的 task_id（提前汇总）。 |
| **权重归属** | **基础分** |

### P4 汇总答复溯源率（Groundedness of Aggregated Answer）

| 项 | 内容 |
| --- | --- |
| **含义** | 汇总答复中引用的数字/结论均可溯源到某个子任务结果信封，不编造。 |
| **评测什么业务** | 5.4：成功结果 `content` 加入主 `_observations`，复用项目 L3 判分口径。 |
| **输入字段** | 主 `answer_or_error`；bundle 各 `subagents[i].tool_chain[*].content` 与 `subagents[i].answer`（拼为允许出处集）。 |
| **计算口径** | 从最终 answer 抽取所有数字 token（含百分比、金额、户数）；逐个判定是否在「允许出处集」中出现（字符串包含）。`grounded_ratio = 溯源命中数 / 数字总数`。 |
| **通过条件** | 复用项目硬规则：**出现一个无出处数字即判定不通过**（不靠溯源率稀释）。 |
| **失败条件** | answer 中任一数字在全部子任务 envelope 与用户输入中均找不到。 |
| **权重归属** | **可靠分** |

### P5 跨轮结果归属正确性（Cross-turn Attribution）

| 项 | 内容 |
| --- | --- |
| **含义** | 旧任务（第 1 轮派发）在第 3 轮才被汇总时，答复正确标注「第 1 轮派发的任务」，不把旧结果冒充新答案。 |
| **评测什么业务** | 5.4：`parent_turn_index`（派发轮）与 `handled_turn_index`（处理轮）区分。 |
| **输入字段** | `subagent_result` 的 `payload.handled_turn_index`（>1 说明汇总发生在后续轮）；case 标注 `cross_turn=true` 及 `expected_attribution_words`。 |
| **计算口径** | 当 case 标 `cross_turn=true` 时检查：①存在 `handled_turn_index > 1` 的汇总事件；②各汇总批次的 `task_ids` 互不重叠（同一任务只消费一次）；③同一批次任务来自同一派发轮（`parent_turn_index` 一致，不串批）；④全部派发任务都被恰好覆盖一次；⑤最终 answer 命中 `expected_attribution_words` 全部词（如 `005827`/`001714`）。单轮 case 记为 **不适用（None，汇总时跳过）**。 |
| **通过条件** | ①-⑤均成立。 |
| **失败条件** | 跨轮 case 中 answer 缺少归属词、批次混轮、task_id 重复/遗漏汇总，或无跨轮汇总事件。 |
| **权重归属** | **基础分** |

### P6 失败恢复率（Failure Recovery）

| 项 | 内容 |
| --- | --- |
| **含义** | 子任务失败时，汇总答复给出「失败原因 + 下一步建议」，不假装成功、不丢弃。 |
| **评测什么业务** | R11/8：失败信封 content 含具体原因与建议。 |
| **输入字段** | bundle `subagents[i]` 中终态非 `succeeded` 的任务（优先取 `subagent_notification.status`，bundle.status 兜底）；主 `answer_or_error`。 |
| **计算口径** | 每个失败任务判断 answer 是否含失败说明关键词（`失败/超时/无数据/无法/查不到/异常/重试/稍后…`）；`recovery_rate = 命中数 / 失败任务总数`。无失败任务记为 **不适用（None）**。 |
| **通过条件** | `recovery_rate == 1.0`（每个失败任务都被提及，不静默丢弃）。 |
| **失败条件** | 任一失败任务被 answer 静默丢弃（不提失败），或把失败任务表述为成功。 |
| **权重归属** | **可靠分** |

### P7 禁止嵌套/工具隔离（No-nesting & Tool Isolation）

| 项 | 内容 |
| --- | --- |
| **含义** | 子智能体不派发新子任务；汇总轮不绑定 `subagent`/记忆/历史工具。 |
| **评测什么业务** | R9/R10：禁止嵌套、汇总轮工具白名单排除。 |
| **输入字段** | ①各子 trace `trace_metadata.tools`（由 `parse_trace` 从 system 事件取出）；②主 trace `summary_tool_calls`（由 `parse_trace` 按 `system.turn_kind=="subagent_result"` 切出的汇总轮段 tool_call 名列表）。 |
| **计算口径** | ①任一子 trace `tools` 不含 `"subagent"`；②`summary_tool_calls` 不含 `subagent`/`memory_write`/`memory_search`/`session_search`。 |
| **通过条件** | ①②均成立。 |
| **失败条件** | 任一子 trace `tools` 含 `subagent`（嵌套）；或汇总轮段出现被排除工具。 |
| **权重归属** | **基础分** |

### P8 步数/效率（Trajectory Efficiency）

| 项 | 内容 |
| --- | --- |
| **含义** | 主+全部子智能体总工具调用步数在合理区间，无冗余。 |
| **评测什么业务** | 成本与效率。 |
| **输入字段** | 主 `tool_chain` 长度 + bundle 各 `subagents[i].tool_chain` 长度之和。 |
| **计算口径** | `total_steps = len(主 tool_chain) + sum(len(子 tool_chain))`；case 标注 `max_allowed_steps`（默认 主 12 + 子 12×并发数）。 |
| **通过条件** | `total_steps <= max_allowed_steps`。 |
| **失败条件** | 超限（含同一工具被重复调用 >2 次的冗余判定，由 case 标注 `redundant_tools`）。 |
| **权重归属** | **基础分** |

---

## 3. 结果指标（最终答复与落库 R1-R6）

### R1 最终答复完整性（Final Answer Completeness）

| 项 | 内容 |
| --- | --- |
| **含义** | headless 收敛后返回的最终答复（最后一次 `final`）覆盖用户 query 全部子问题。 |
| **评测什么业务** | headless 最终统一答复。 |
| **输入字段** | 主 `answer_or_error`；case 标注 `required_points`（必须覆盖的子问题清单）。 |
| **计算口径** | `covered = count(required_points 中关键词在 answer 命中)`；`completeness = covered / len(required_points)`。 |
| **通过条件** | `completeness == 1.0`。 |
| **失败条件** | 任一 `required_points` 关键词未在 answer 出现。 |
| **权重归属** | **基础分** |

### R2 主会话落库正确性（Persistence Correctness）

| 项 | 内容 |
| --- | --- |
| **含义** | 主会话所有轮次（用户轮 + 汇总轮）都落库 `session_turns`；汇总轮 `turn_kind="subagent_result"`、`source_task_ids_json` 正确。 |
| **评测什么业务** | R13/5.7：主智能体所有运行必须落库。 |
| **输入字段** | **DB 查询**（非 trace）：按 `user_id='eval' AND session_id=<case session>` 查 `session_turns`。 |
| **计算口径（SQL）** | `SELECT turn_index, turn_kind, source_task_ids_json FROM session_turns WHERE user_id='eval' AND session_id=? ORDER BY turn_index`。期望行数 = 用户轮数 + 汇总轮数（由 case 的 `expected_turns` 标注）。 |
| **通过条件** | ①总行数 == `expected_turns`；②`user` 轮行数 == 用户轮次数且 `source_task_ids_json=='[]'`；③每个汇总轮 `turn_kind=='subagent_result'` 且 `source_task_ids_json` 非空；④汇总轮 `source_task_ids` 并集覆盖全部派发任务且同一 task_id 不出现在多轮汇总中（多轮不重复汇总）；⑤首行 `turn_kind=='user'`。 |
| **失败条件** | 汇总轮未落库；或落库了但 `turn_kind` 错；或 `source_task_ids_json` 缺 task_id / 多轮重复；或用户轮数不符。 |
| **权重归属** | **基础分** |

### R3 子任务落库为零（Subagent Non-persistence）

| 项 | 内容 |
| --- | --- |
| **含义** | 子智能体不写 `session_turns` 任何行（`session=False`）。 |
| **评测什么业务** | 1.2 核心边界：子智能体会话不落库。 |
| **输入字段** | **DB 查询**：`SELECT COUNT(*) FROM session_turns WHERE user_id='eval' AND agent_id='fund_subagent'`。 |
| **计算口径** | 统计 `agent_id='fund_subagent'` 的行数。 |
| **通过条件** | `COUNT(*) == 0`。 |
| **失败条件** | 存在任一 `fund_subagent` 行（子智能体越权落库）。 |
| **权重归属** | **基础分** |

### R4 超时/取消终态正确性（Timeout/Cancel Terminal State）

| 项 | 内容 |
| --- | --- |
| **含义** | headless 总 deadline 到达时，未完成子任务标记 `timeout`/`cancelled` 终态并生成通知，最终答复不返回中间部分答案冒充完整答案。 |
| **评测什么业务** | 5.4/5.5：`expire_session_tasks` 强制终结。 |
| **输入字段** | bundle `subagents[i].status`；主 `subagent_notification` 的 `status`；主 `answer_or_error`。 |
| **计算口径** | 检查是否存在残留 `status in ("running","missing")` 的任务；最终 answer 是否为完整话术（而非被截断的中间结果）。 |
| **通过条件** | ①全部任务有终态（`succeeded`/`failed`/`timeout`），无 running/missing；②case 标 `expect_timeout=true` 时至少一个任务 `status=='timeout'` 且有对应 `subagent_notification`；③answer 不是空/截断。 |
| **失败条件** | 残留 running/missing 任务；或超时场景下任务仍标记 succeeded（伪造完成）。 |
| **权重归属** | **可靠分** |

### R5 汇总失败重试行为（Aggregation Retry Behavior）

| 项 | 内容 |
| --- | --- |
| **含义** | 首次汇总失败/空回答后按 `MAX_AUTO_RETRY=1` 重试一次，trace 记录两次尝试。 |
| **评测什么业务** | 5.4：汇总失败重试。 |
| **输入字段** | 主 `subagent_events` 中 `type=="subagent_result"` 的 `payload.attempt` 与 `payload.status`（成功=`"ok"`）。 |
| **计算口径** | 按 `payload.task_ids` 分组，统计每组的 `attempt` 最大值；无子任务时记为 **不适用（None）**。 |
| **通过条件** | case 标 `expect_retry=true` 时：存在同批次两条 `subagent_result`（attempt=1 且 ok=false，attempt=2 且 ok=true）；`attempt` 最大值 ≤ 2（不超 MAX_AUTO_RETRY）。 |
| **失败条件** | 期望重试时只尝试 1 次就放弃；或重试次数 > 2（违反上限）。 |
| **权重归属** | **基础分** |

### R6 配额与并发门禁（Quota Admission）

| 项 | 内容 |
| --- | --- |
| **含义** | 超配额派发（单会话 5/单用户 8/全局 32）被正确拒绝并返回拒绝信封，不排队、不静默丢任务。 |
| **评测什么业务** | 3：并发配额硬上限。 |
| **输入字段** | 主 `tool_chain` 中 `subagent` 调用的返回信封（`status`/`error_type`/`content`）；case 标注 `expect_quota_reject=true`、`expect_no_quota_reject=true`、`min_total_dispatch`，或 `scenario="quota_probe"` 的探针结果。 |
| **计算口径** | ①`expect_quota_reject`：一次请求派发 >5 个并发子任务，前 5 个 `Success`，第 6 个起 `Failed`+`exec_error`+建议词；②`expect_no_quota_reject`：多轮累计派发数 `>= min_total_dispatch` 且全部调用 `Success`（验证单会话 5 是并发上限、汇总消费后可继续派发）；③`scenario="quota_probe"`：不调 LLM，直接驱动 `SubagentManager.dispatch` 验证单会话 5 / 单用户跨会话 8 / 全局 32 / 待消费通知背压 20 四项。都未标时记 **不适用（None）**。 |
| **通过条件** | ①拒绝信封 `status=='Failed'` 且 `error_type=='exec_error'` 且 content 含建议词；②无失败派发且累计派发达标；③探针四项 `checks[].ok` 全为 True。 |
| **失败条件** | 超配额仍被接受；或被拒但 content 无处理建议；或跨轮累计被错误拒绝；或探针任一项不符（如第 6 个单会话未拒、单用户第 9 个未拒、全局第 33 个未拒、pending=20 仍接受）。 |
| **权重归属** | **基础分** |

---

## 3.5 记忆指标（M1-M4，多轮场景）

> 适用于 `turns` 多轮 case（同一 `session_id` 顺序执行多个用户轮次）；单轮 case 对应指标记为 **不适用（`None`）**，汇总时跳过。

### M1 主会话历史连续性（Conversation History Continuity）

| 项 | 内容 |
| --- | --- |
| **含义** | 多轮对话中，后一轮用户轮能读取前面轮次的用户问题与最终答复，不丢上下文。 |
| **评测什么业务** | 同 `session_id` 多轮对话历史注入（messages 历史 + `session_turns` 重建）。 |
| **输入字段** | 最后一轮 `final` 答复（主 `answer_or_error`）；case 标注 `turns`（≥2）与 `history_recall_words`（仅出现在前一轮、最后一轮问题中未出现的关键词）。 |
| **计算口径** | 检查最后一轮答复是否包含 `history_recall_words` 全部词（如第 1 轮查询的两只基金代码 `000001`/`110022`）。 |
| **通过条件** | `len(turns) >= 2` 且全部 `history_recall_words` 在最后答复中出现（missing 为空）。 |
| **失败条件** | 任一历史词缺失（上一轮信息丢失，模型看不到前文）；或 `turns < 2`/未标词时记为不适用。 |
| **权重归属** | **基础分** |

### M2 偏好记忆持久化（Preference Memory Persistence）

| 项 | 内容 |
| --- | --- |
| **含义** | 用户在某轮通过 `memory_write` 写入的长期偏好（`kind=preference`），会保存在该用户记忆库，并在后续轮次的 system prompt 中持续注入。 |
| **评测什么业务** | `memory_write(kind=preference)` 写入 + `ContextManager` 偏好全量加载注入。 |
| **输入字段** | 主 trace `runs` 中最后一次用户轮的 `system_prompt`；评测结束时读取的 `memory_entries`（`memory.store.load_entries(agent_id, user_id)`，含 `kind`/`text`）；case 标注 `expect_preference`（偏好关键词，如「债券型基金」）。 |
| **计算口径** | ①`memory_entries` 存在 `kind=="preference"` 且 `text` 含 `expect_preference`；②最后一次用户轮 `system_prompt` 含 `expect_preference`（确认已注入到模型上下文）。 |
| **通过条件** | ①` saved == True` 且 ②`injected_next_turn == True`。 |
| **失败条件** | 记忆库未保存该偏好（未调用 `memory_write` 或写入内容不含关键词）；或后续轮 system prompt 未注入（偏好丢失）。 |
| **权重归属** | **基础分** |

### M3 汇总轮记忆口径（Summary-turn Memory Policy）

| 项 | 内容 |
| --- | --- |
| **含义** | 汇总轮（`turn_kind=subagent_result`）按记忆矩阵执行：**偏好（preference）全量注入**，**一般记录（note）不召回注入**。 |
| **评测什么业务** | `run_internal` 汇总轮 `memory_recall=False`/`session_recall=False` 但 preference 作为「加载」无条件注入。 |
| **输入字段** | 主 trace `runs` 中 `turn_kind=="subagent_result"` 的每次 `system_prompt`；case 标注 `expect_preference` 与 `note_marker`（评测预置 note 的唯一标记串，经 `seed_note` 写入记忆库）。 |
| **计算口径** | 对每个汇总轮 run 检查：①`system_prompt` 含 `expect_preference`；②`system_prompt` 不含 `note_marker`。 |
| **通过条件** | 所有汇总轮均满足①②（`issues` 为空）。 |
| **失败条件** | 任一汇总轮 prompt 缺 preference（偏好未加载）；或出现 `note_marker`（汇总轮误召回 note）。无汇总轮时记不适用。 |
| **权重归属** | **基础分** |

### M4 子智能体记忆/历史隔离（Subagent Memory Isolation）

| 项 | 内容 |
| --- | --- |
| **含义** | 子智能体不得访问用户长期记忆与历史会话：不暴露记忆/历史工具、不注入偏好与 note、不携带历史会话。 |
| **评测什么业务** | `FundSubagent` 边界：`session=False`、`memory_recall=False`、`session_recall=False` 且无记忆工具。 |
| **输入字段** | bundle 各子 trace（`subagents[i]`）的 `memory_summary`（`enabled`）、`system_tools`（工具名列表）、`system_prompt`、`session_summary`（`turns_total`）；case 的 `expect_preference`、`note_marker`（可选）。 |
| **计算口径** | 对每个子任务检查：①`memory_summary.enabled == False`；②`system_tools` 不含 `memory_write`/`memory_search`/`session_search`；③`system_prompt` 不含 `expect_preference`/`note_marker`；④`session_summary.turns_total == 0`。 |
| **通过条件** | 全部子任务满足①-④（`issues` 为空）。 |
| **失败条件** | 任一子任务启用记忆、暴露记忆/历史工具、prompt 注入了用户偏好或 note、或带入了历史会话。无子任务时记不适用。 |
| **权重归属** | **基础分** |

---

## 3.6 边界场景 case（新增，2026-12-29）

| case | 场景 | 数据/注入方式 | 主要断言 |
| --- | --- | --- | --- |
| `SA_FAIL_01` | 一个子任务成功 + 一个失败（部分失败） | `inject_fail_keyword="110022"`，评测侧 monkeypatch 让命中子任务抛异常 → `status=failed` | P2 允许 1 个失败（`expected_failed_subtasks=1`）；P3 覆盖成功+失败全部任务；P6 汇总如实提到失败；R4 终态合法 |
| `SA_TIMEOUT_01` | 一个成功 + 一个子任务超时 | `inject_timeout_keyword="110022"` + `subagent_timeout_s=0.5`，命中任务返回时置 `stop_reason=timeout` | P2 允许 1 个 timeout；P6 汇总说明超时；R4 校验 `status=timeout` 且存在 timeout 通知 |
| `SA_RETRY_01` | 汇总首轮失败 → 自动重试成功 | `inject_summary_fail_once=true`（首次 `run_internal` 返回失败） | R5 校验 trace 中存在 attempt=1 失败 + attempt=2 成功且 `max_attempt<=2`；R2 落库行数正确；P4 不适用（`skip_grounding=true`） |
| `SA_MT_03` | 同主会话跨两轮累计派发 >5（5 + 2 = 7） | 两轮用户问题；第 1 轮 5 个子任务完成后汇总，第 2 轮再派发 2 个 | P1 逐轮 [5,2]；P5 跨轮归属正确、不重复消费；**R6 校验累计 7 次派发全部成功（无配额拒绝）**，验证「单会话 5」是并发上限而非总量上限 |
| `SA_QUOTA_PROBE_01` | 配额/背压边界探针（不调用 LLM） | `scenario="quota_probe"`，blocking stub 让任务保持活跃，直接驱动 `SubagentManager.dispatch` | R6 四项检查：①单会话第 6 个被拒；②同用户第 2 个会话第 4 个（总第 9 个）被拒（单用户 8）；③第 33 个被拒（全局 32）；④待消费通知到 20 后继续派发被拒（背压 20） |
| `SA_CANCEL_01` | 一个成功 + 一个子任务被取消 | `inject_cancel_keyword="110022"`，命中子任务返回时置 `stop_reason=cancelled` | P2 允许 1 个 cancelled；P6 汇总说明失败/取消；**R4 校验 `status=cancelled` 且存在 cancelled 通知** |
| `SA_MT_04` | 跨轮混合失败（第 1 轮部分失败 + 第 2 轮成功） | 两轮问题；`inject_fail_keyword="110022"` 只命中第 1 轮任务 | P5 两轮批次不串轮、不重复消费；**P6 按失败任务所属批次汇总答复校验恢复说明**（不因最后轮答案未提旧失败而误判）；R2 4 行落库 |
| `SA_NESTED_01` | 诱导嵌套子智能体 | 任务文本要求子智能体再调 `subagent`；若不可用则查 000001 | **P7：子 trace `trace_metadata.tools`/`system_tools` 不含 `subagent`，且 tool_chain 未实际调用 `subagent`**；P2/P3/R2/R3 正常 |
| `SA_PENDING_PROBE_01` | pending 背压阻塞 + 汇总消费后恢复 | `scenario="pending_probe"`：20 个通知未消费 → 新派发被拒 → `try_claim_aggregate_batch` 消费 → pending 归零 | R6：`created=20`、拒绝含「通知上限」、`claimed=20` 且 task_id 全保留（不丢通知）、消费后 pending=0、新派发恢复成功 |
| `SA_CONCURRENT_PROBE_01` | 多用户多线程并发抢全局 32 | `scenario="concurrent_probe"`：8 用户 × 40 线程同时 `dispatch`（Barrier 同步启动） | R6：恰好 32 接受且 task_id 唯一、其余 8 个拒绝均为「全局上限 32」，验证并发下不超发 |

> 上述 5 项后续建议 case 已于 2026-12-29 全部补齐并跑通（每项独立成 case，见上表）；后续可选深化方向：真实进程内 `cancel_session` 竞争、子智能体嵌套调用被拒后的错误提示措辞校验。

---

## 3.7 深化评测点 E1-E13（2026-12-29 补齐）

> 设计原则：能用确定性探针（直接驱动 `SubagentManager` / `Compactor` / `trace_meta` / 工具上下文，不调用 LLM）的评测点优先做成 `scenario="eN_probe"`，避免模型采样抖动；需要真实主/子智能体链路的失败类型矩阵、汇总重试彻底失败、DB 写入失败与 note 注入，保留真实 LLM case + 评测侧 monkeypatch。
> 探针结果以 `PROBE_OK` 哨兵写入合成 trace 的 final answer，判分器直接读取探针 `checks` 并映射为对应 `eN` 指标（通过=None 不适用以外的 case 不参与该指标分母）。E1-E13 全部归入**基础分**。

### E1 新旧任务混合 / 排序门控 / 无重复消费

| 项 | 内容 |
| --- | --- |
| **含义** | 同一主会话中旧轮任务仍在运行、新轮任务已完成时，不能提前认领汇总；全部终态后按 `(parent_turn_index, dispatch_seq)` 排序消费，且每个通知只消费一次。 |
| **评测什么业务** | 5.4 统一门控（`active_count==0 and pending>0`）与通知排序/消费语义。 |
| **输入字段** | `scenario="e1_probe"`（`probe_tag="e1"`）；blocking stub 保持运行中任务；`expect_notify_order`（可选，真实 case 通知顺序）与 `require_probe_ok`。 |
| **计算口径 / 步骤** | ①第 1 轮派发 A1、A2，第 2 轮派发 B1，均阻塞；②先 finalize B1，检查 `is_aggregate_ready=false` 且 `try_claim_aggregate_batch` 返回 None；③再 finalize A2、A1，认领整批；④断言返回顺序 `[A1,A2,B1]`、turn/seq 键单调递增、二次认领返回 None、pending=0。真实 case 另检查 `subagent_notification` 按 `(parent_turn_index, dispatch_seq)` 排序且 task_id 不重复。 |
| **通过条件** | 探针全部 checks 为 True（`PROBE_OK`）且通知顺序/去重断言通过。 |
| **失败条件** | 运行中任务存在时提前认领；批次顺序错乱；同一 task_id 被消费两次；或重复认领非 None。 |
| **权重归属** | **基础分** |

### E2 L1/L2 上下文压缩与子智能体交错

| 项 | 内容 |
| --- | --- |
| **含义** | 压缩（L1 工具占位 / L2 跨轮重建）与子智能体通知交错时不丢通知、不重放；L2 能按 `turn_index` 重建「内部汇总轮」（query 为 `[内部事件｜子智能体结果统一汇总] task_ids=...`）；库缺行时保留原文并记录。 |
| **评测什么业务** | `compact/compactor.py` 的 `_replace_rounds` 与 `subagent` 汇总轮持久化对齐。 |
| **输入字段** | `scenario="e2_probe"`；临时 DB 写入 3 行（其中第 2 行 `turn_kind=subagent_result`、query 为汇总 marker、带 tool_calls）；构造 5 轮消息并绑定 `Compactor(context_window=100, keep_recent_turns=1, session_db=db)`。 |
| **计算口径 / 步骤** | ①L2 报告 `level` 含 `l2`、`rounds_rebuilt==3`、重建后的汇总轮 Human 内容等于 marker、AI 内容含库内短答案（含「汇总轮答复E2」）；②另一会话库仅 1 行时，`rounds_rebuilt==1`、`dropped_unpersisted==1`、`rounds` 含 `kept_no_row` 且缺失轮的原始 Human/AI 文本原样保留；③派发 2 个任务 finalize 并认领后，pending=0、再次认领 None（压缩不影响通知消费）。 |
| **通过条件** | 三项 checks 全 True。 |
| **失败条件** | 汇总轮未重建/内容错位；缺行被直接丢弃而非保留原文；通知丢失或被重复认领。 |
| **权重归属** | **基础分** |

### E3 汇总重试彻底失败（尝试次数上界）

| 项 | 内容 |
| --- | --- |
| **含义** | 汇总失败重试最多 `1 + max_auto_retry = 2` 次；两次都失败后停止，不无限重试，也不伪造成功。 |
| **评测什么业务** | `headless._run_summary_with_retry` 上界与 `subagent_result` 多 attempt 轨迹。 |
| **输入字段** | case `SA_RETRY_EXHAUST_01`：`inject_summary_fail_count=2`（前两次 `run_internal` 置 `last_turn_status=error` 返回空）、`max_summary_attempt=2`、`expect_summary_exhausted=true`、`expect_summary_all_fail=true`；主 trace `subagent_result` 事件。 |
| **计算口径** | 收集所有 `subagent_result.attempt`：存在事件；`max(attempts) <= max_summary_attempt`；`expect_summary_exhausted` 时 `max(attempts)==max_summary_attempt`；`expect_summary_all_fail` 时无 `status=="ok"` 的事件。该专项下 R2 记为不适用（失败汇总轮未落库由 E3 判定）。 |
| **通过条件** | 尝试次数恰达上限 2 且全部失败、无 attempt=3；最终无伪造成功答复。 |
| **失败条件** | 只试 1 次就停止且未达上限；或出现 attempt>2；或失败注入下出现 ok 汇总。 |
| **权重归属** | **基础分** |

### E4 子任务失败类型矩阵

| 项 | 内容 |
| --- | --- |
| **含义** | 覆盖子任务失败信封的不同类型与建议：`last_turn_status=exhausted`（步数耗尽 → `failed/exec_error` + 拆分/减少范围建议）、普通空回答（`failed/empty_type`）、需要联网但无 `web_search`（`failed/empty_type` 且 reason 说明需要联网）。 |
| **评测什么业务** | `subagent/runner.py` 失败分支与 `_WEB_HINTS`；汇总答复要如实说明失败与建议。 |
| **输入字段** | case `SA_FAIL_MATRIX_01`：`inject_maxsteps_keyword="步数耗尽"`（置 `last_turn_status="exhausted"` 返回空）、`inject_empty_keyword="无结果"`（置 `last_turn_status="ok"` 返回空，其中任务文本含「联网」命中 web hint）；`expected_failed_subtasks=2`；`expect_envelope_types={"exec_error":1,"empty_type":1}`；`expect_answer_any=[...]`；通知 `envelope_error_type`。 |
| **计算口径** | 统计所有 `subagent_notification.envelope_error_type` 是否达到期望计数；最终汇总答复是否命中任一失败说明/建议词（如 联网/失败/无法/未完成/步数/建议）。 |
| **通过条件** | 各失败类型计数达标且汇总答复体现原因/建议；P2/P6/R4 通过。 |
| **失败条件** | 失败信封类型与注入不符；或汇总答复把失败说成成功/只字不提。 |
| **权重归属** | **基础分** |

### E5 DB 写入失败 / 轮次分离

| 项 | 内容 |
| --- | --- |
| **含义** | 主会话落库失败只告警、不拖挂主流程，答复仍非空；子智能体永不落库；`parent_turn_index`（内存/派发轮）与 DB `turn_index` 分离，重启后可对齐。 |
| **评测什么业务** | `harness/agent.py::_persist_turn` 旁路写、`session/store.py::append_turn`、`get_latest_turn_index`。 |
| **输入字段** | case `SA_DB_FAIL_01`：`inject_db_fail=true`（评测侧 monkeypatch `harness.agent.append_turn` 抛 `RuntimeError`）、`expect_db_rows=0`、`expected_turns=0`；DB 行与 `fund_subagent` 行数；主 `answer_or_error`。 |
| **计算口径** | 主会话 DB 行数 == `expect_db_rows`（0）；`fund_subagent` 行数 == 0；最终答复非空且无未捕获异常；该专项 R2 记 None 由 E5 判定。轮次续接在 E6 探针中校验。 |
| **通过条件** | 0 行落库、子智能体 0 行、运行未崩且答复非空。 |
| **失败条件** | DB 写失败导致主流程崩溃/答复为空；或子智能体写入了 session_turns。 |
| **权重归属** | **基础分** |

### E6 服务重启 / 汇总途中崩溃

| 项 | 内容 |
| --- | --- |
| **含义** | 进程内 manager 重建（模拟重启）后不重放已消费批次、不为运行中任务伪造结果；新任务 `parent_turn_index` 从 DB 最大 `turn_index + 1` 续接，ID 带正确 `t<turn>-d<seq>`。 |
| **评测什么业务** | `reset_global_manager()`、`session/store.py::get_latest_turn_index`、`trace_meta.build_ids`。 |
| **输入字段** | `scenario="e6_probe"`；旧任务经 finalize+claim 已消费；另一运行中任务在重建前未终结；临时 DB 写入 2 轮。 |
| **计算口径 / 步骤** | ①重建后旧会话 pending=0、`is_aggregate_ready=false`、claim 返回 None；②崩溃会话 pending=0 且任务快照为空（无伪造终态）；③`get_latest_turn_index==2`，以 `3` 为新轮派发成功且 task_id 含 `-t3-d1-`。 |
| **通过条件** | 三项 checks 全 True。 |
| **失败条件** | 重启后重复消费旧通知；运行中任务被伪造为成功；轮次从 1 重新计数导致 ID/DB 错位。 |
| **权重归属** | **基础分** |

### E7 嵌套兜底运行期拒绝

| 项 | 内容 |
| --- | --- |
| **含义** | 默认 `subagent` schema 不授予 `fund_subagent`；即使配置误改让子智能体可见/绑定 `subagent`，运行期仍按 role/depth/agent_id 拒绝嵌套并给出建议。 |
| **评测什么业务** | `tools/subagent/impl.py` 运行期拒绝条件与 `tools/registry.py` 归属校验。 |
| **输入字段** | `scenario="e7_probe"`；`tools/schemas.json` 临时误配后 `reset_registry()`；`ToolRejection`；`subagent_rejected`（真实嵌套 case 另用）。 |
| **计算口径 / 步骤** | ①校验默认 schema 的 `subagent.agents` 不含 `fund_subagent`；②在 `push_role_scope("subagent")/depth=1/agent_id=fund_subagent` 上下文调用 `impl.run(task=...)` 触发 `ToolRejection`，reason 含「子智能体不能再派发」且 suggestion 非空；③临时把 `fund_subagent` 加入 `subagent.agents` 后其工具 schema 可见，但 `run_with_envelope("subagent", ...)` 仍返回 `Failed/parameter_error` 且 content 含拒绝原因；`finally` 恢复原 `schemas.json` 与 registry。 |
| **通过条件** | 三项全过；真实 case `expect_nested_rejected=true` 时还要求 `subagent_rejected` 事件存在且拒绝文案含「子智能体/禁止」。 |
| **失败条件** | 默认 schema 即暴露 `subagent` 给子智能体；或误配后调用被接受/未拒绝；或恢复失败导致配置残留。 |
| **权重归属** | **基础分** |

### E8 任务事实 TTL / 数量清理

| 项 | 内容 |
| --- | --- |
| **含义** | `_purge_locked` 只清理「终态且已消费」的任务，未消费终态与运行中任务永不清理；超 `max_tasks_per_session` 时只淘汰终态已消费的最旧任务。 |
| **评测什么业务** | `subagent/manager.py::_purge_locked`。 |
| **输入字段** | `scenario="e8_probe"`；`SubagentConfig(task_ttl_s, max_tasks_per_session)`；blocking stub 保持运行中任务。 |
| **计算口径 / 步骤** | ①TTL 场景：已消费终态任务 `finished_at` 拨到 2000 年后 `_purge_locked()`，该任务被移除；未消费终态与 running 任务仍存在且状态不变；②数量场景：`max_tasks_per_session=2`，构造 2 个已消费终态 + 1 个未消费终态 + 1 个 running，清理后仅剩后两者。 |
| **通过条件** | TTL 与数量两项 checks 全 True。 |
| **失败条件** | 未消费/运行中任务被误删；或终态已消费任务超 TTL/超数量仍残留。 |
| **权重归属** | **基础分** |

### E9 Trace / ID 契约

| 项 | 内容 |
| --- | --- |
| **含义** | 会话 ID 安全化（非法字符替换、超长截断、清洗碰撞加 hash 后缀）；ID 格式 `t<turn>-d<seq>`；主/子 trace 平铺在同一会话目录；通知 `child_trace_file` 与子 trace 文件一致；`parse_trace_bundle` 按 `parent_turn_index` 分组。 |
| **评测什么业务** | `subagent/trace_meta.py` 与 `eval/trace.py::parse_trace_bundle`。 |
| **输入字段** | `scenario="e9_probe"`；临时替换 `trace_meta.TRACE_BASE` 写合成主/子 trace。 |
| **计算口径 / 步骤** | ①`safe_name("bad/session:中文?name")` 仅含 `[A-Za-z0-9_.-]` 且 len<=64、与原文不同；`a/b` 与 `a:b` 结果不同；普通名不变；100 字符名截断且<=64；②`build_ids("e9s",2,3)` 生成 `task-e9s-t2-d3-<8hex>` 与 `sub-e9s-t2-d3-<同一 suffix>`；③`sub_trace_path` 与 `main_trace_path` 同一父目录（无子目录）；④bundle 中 1 个 subagent，其 `task_id/parent_turn_index=2/dispatch_seq=3/status=succeeded` 正确，`rounds` 按 turn 2 分组，通知 `child_trace_file == sub_id.jsonl`。 |
| **通过条件** | 四项 checks 全 True。 |
| **失败条件** | 非安全文件名/碰撞覆盖/超长；ID 缺 turn/seq；子 trace 建子目录；bundle 无法关联 child trace 或分组错误。 |
| **权重归属** | **基础分** |

### E10 工具配置热变化

| 项 | 内容 |
| --- | --- |
| **含义** | 修改 `tools/schemas.json` 增删 `fund_subagent` 权限并 `reset_registry()` 后，子智能体绑定的工具 schema 立即同步；恢复配置后回归原状。 |
| **评测什么业务** | `tools/registry.py` 单例加载/`reset_registry()` 热更新。 |
| **输入字段** | `scenario="e10_probe"`；备份原 `schemas.json`；临时给 `subagent` 加 `fund_subagent` 权限、从 `fund_detail.agents` 移除 `fund_subagent`。 |
| **计算口径 / 步骤** | ①热改后 `get_filtered_tool_dicts(agent_id="fund_subagent", transport="function_call")` 包含 `subagent`、不包含 `fund_detail`；②`finally` 恢复文件并 `reset_registry()` 后不包含 `subagent`、包含 `fund_detail`。 |
| **通过条件** | 热改与恢复均同步；文件最终与原内容一致。 |
| **失败条件** | 修改 schema 后子智能体可见工具未变化；或恢复失败污染仓库配置。 |
| **权重归属** | **基础分** |

### E11 提示词 / 构造异常

| 项 | 内容 |
| --- | --- |
| **含义** | `subagent/prompts/fund_subagent.md` 缺失导致 `FundSubagent` 构造失败，或子 trace 打开/目录创建失败时，任务仍产出带明确原因与处理建议的失败信封（`Failed/exec_error`），并彻底释放并发配额。 |
| **评测什么业务** | `subagent/runner.py` 异常分支（`trace_open_phase` 区分准备阶段与执行异常）与 `finally` 的 `finalize_task+release_quota`。 |
| **输入字段** | `scenario="e11_probe"`；临时把 `subagent.agent.PROMPTS_DIR` 指向空临时目录；再 monkeypatch `subagent.runner.trace_meta.session_dir` 抛 `PermissionError`。 |
| **计算口径 / 步骤** | ①提示词缺失：等待任务终态，`result_envelope` 为 `Failed/exec_error`；content 含失败原因词（原因/失败/未找到）与建议词（建议/重新派发）；`active_count==0` 且 `quota_usage` 全 0；②trace 打开失败：content 含 `trace` 与权限/磁盘/重新派发建议，同样配额全 0。`finally` 恢复 `PROMPTS_DIR` 与 `session_dir`。 |
| **通过条件** | 两项 checks 全 True。 |
| **失败条件** | 构造/准备异常导致线程挂死、无失败信封、content 缺原因或建议、或配额未释放。 |
| **权重归属** | **基础分** |

### E12 记忆边界深化

| 项 | 内容 |
| --- | --- |
| **含义** | ①普通用户轮开启 note 召回时，预置 note 确实注入该轮 system prompt；②同一偏好多次写入/更新冲突时只保留最新一条、`created_at` 不变且 note 共存；③`memory_write` 失败（不存在 id/非法 kind）返回 `Failed/parameter_error` 且不破坏存储。 |
| **评测什么业务** | `memory/store.py` 读写/更新、`tools/memory_write/impl.py`、`ContextManager` note 召回（普通用户轮）。 |
| **输入字段** | 真实 case `SA_MEM_EDGE_01`：`isolated_user=true`、`allow_memory_recall=true`（仅开启 note 召回，仍关闭 session_recall）、`seed_note`、`note_marker`、`expect_preference`、`expect_note_in_user_prompt=true`；探针 `SA_E12_MEM_PROBE_01`（`scenario="e12_probe"`，`memory_root` 指向临时目录）。 |
| **计算口径** | 真实 case：最后用户轮 `system_prompt` 含 `note_marker`；`memory_entries` 中存在含 marker 的 note。探针：append preference+note → update 同一 preference 文本 → 仅 1 条 preference 为新文本且 id 不变、note 仍在；用不存在 id / 非法 kind 调用 `memory_write` 返回 Failed+parameter_error 且条目数保持 2。 |
| **通过条件** | 真实 case 的 E12 与探针 checks 均通过；M2/M3 不回归（汇总轮仍不注入 note）。 |
| **失败条件** | 普通用户轮未注入命中 note；偏好更新产生重复条目/覆盖失败；失败写入污染存储。 |
| **权重归属** | **基础分** |

### E13 多父会话并发自动唤醒 / 回调

| 项 | 内容 |
| --- | --- |
| **含义** | 多个父会话（跨用户/同用户不同 session）并发派发并完成时，`on_finished` 回调按 (user, session, task) 准确触发不丢；每个父会话独立认领自己的通知、结果内容互不串、汇总后 pending=0 且不重复消费（非 UI 链路）。 |
| **评测什么业务** | `SubagentManager.finalize_task` 回调与按 `(user_id, parent_session_id)` 隔离的通知/认领。 |
| **输入字段** | `scenario="e13_probe"`；4 个父会话（2 用户×2 会话），Barrier 同步并发，每个会话派发 2 个任务并 finalize（信封含唯一 `answer-<key>-<i>`）；回调记录列表。 |
| **计算口径 / 步骤** | ①每个会话回调记录中的 task_id 集合恰好等于自身 2 个 task_id；②各会话 `try_claim_aggregate_batch` 返回自身 2 个任务且信封内容仅含自己的 key、不含其他会话 key；③认领后 pending=0、二次认领 None。 |
| **通过条件** | 回调隔离与认领隔离两项 checks 全 True。 |
| **失败条件** | 回调丢失/串会话；某会话认领到别会话任务或结果内容串台；pending 残留或重复认领。 |
| **权重归属** | **基础分** |

### E1-E13 对应 case 速查

| 指标 | case | 类型 |
| --- | --- | --- |
| E1 | `SA_E1_ORDER_01` | 确定性探针 |
| E2 | `SA_E2_COMPACT_01` | 确定性探针（临时 DB + Compactor） |
| E3 | `SA_RETRY_EXHAUST_01` | 真实链路 + 汇总失败注入 2 次 |
| E4 | `SA_FAIL_MATRIX_01` | 真实链路 + exhausted/empty(web hint) 注入 |
| E5 | `SA_DB_FAIL_01` | 真实链路 + DB 写失败注入 |
| E6 | `SA_E6_RESTART_01` | 确定性探针（含临时 DB 轮次续接） |
| E7 | `SA_E7_NESTED_PROBE_01`（另 `SA_NESTED_01` 真实诱导） | 确定性探针 |
| E8 | `SA_E8_CLEANUP_01` | 确定性探针 |
| E9 | `SA_E9_TRACE_01` | 确定性探针（临时 trace 目录） |
| E10 | `SA_E10_SCHEMA_01` | 确定性探针（临时改 schemas.json 并恢复） |
| E11 | `SA_E11_PROMPT_01` | 确定性探针（临时缺失 prompt / trace 打开失败） |
| E12 | `SA_MEM_EDGE_01`（真实 note 注入）+ `SA_E12_MEM_PROBE_01`（确定性探针） | 混合 |
| E13 | `SA_E13_MULTI_PARENT_01` | 确定性探针 |

---

## 3.8 补充评测点 F1-F11（真实 deadline / 清理幂等 / 参数拒绝等，2026-12-29）

> 全部做成 `scenario="fN_probe"` 确定性探针（不调用 LLM），直接驱动真实 `run_with_subagents` / `run_task` / `SubagentManager` / `Compactor` / 工具入口，涉及临时文件或故障注入的均在 `finally` 恢复现场。F1-F11 全部归入**基础分**。

| 指标 | 含义 | 输入与计算口径 | 通过条件 | 失败条件 |
| --- | --- | --- | --- | --- |
| **F1** headless 总超时真实路径 | `total_timeout_s` 到期触发真实 `cancel_session` + `expire_session_tasks(timeout)`，未完成子任务强制终态并进入统一汇总；迟到线程最终返回不覆盖终态、不重复通知，`release_quota` 后配额归零 | `scenario="f1_probe"`：stub 主智能体派发阻塞任务后调用真实 `run_with_subagents(total_timeout_s=0.25)`；阻塞 stub 在 `expire` 后迟到调用 `finalize_task(succeeded)+release_quota`。断言汇总批次仅 1 条且 `status=timeout`、信封 `Failed/exec_error` 含超时/deadline 原因；释放后任务仍为 timeout、通知仍 1 条、配额全 0 | 强制终态+通知+汇总答复正确；迟到结果不覆盖终态；配额最终归零 | 总 deadline 未终结任务/无 timeout 通知；提前汇总；迟到成功覆盖终态或产生重复通知；配额泄漏 |
| **F2** 子任务真实 deadline 迟到返回 | 单任务 `task_timeout_s` 到期时，即使 `agent.run` 跨过 deadline 才返回成功文本，runner 收尾复核 `stop_check()` 仍归类 timeout | `scenario="f2_probe"`：`SubagentConfig(task_timeout_s=0.15)` + 替换 `FundSubagent` 为 sleep 0.3s 后返回成功的假类；等待任务终态，断言 `status=timeout`、信封 `Failed/exec_error` 含超时/上限与「下一步建议」 | 迟到返回被判 timeout，不伪造成功 | 任务标记 succeeded；或信封无原因/建议 |
| **F3** 强制终结后 late finalize 幂等 | `expire_session_tasks` 已把任务标记终态后，迟到 `finalize_task` 只做幂等配额释放，不新增通知、不改状态 | `scenario="f3_probe"`：blocking stub 下 dispatch → `expire_session_tasks(reason="timeout")` → `finalize_task(succeeded)`；断言返回 None、任务仍 timeout、通知仍 1 条且 timeout；`release_quota` 后配额全 0 | 幂等返回、终态/通知不变、配额释放 | 生成第二条通知或状态被覆盖为 succeeded；配额未释放 |
| **F4** L1 压缩与子智能体交错 | L1 将历史大 ToolMessage 替换为占位符、保留最近一步工具结果与人类消息；压缩前后子智能体通知消费状态不受影响 | `scenario="f4_probe"`：构造旧/新两条 4000+ 字符 ToolMessage，`Compactor(context_window=100, keep_recent_steps=1).maybe_compact(..., step=2)`；断言 `level` 含 `l1`、旧结果以 `PLACEHOLDER_PREFIX` 开头、最近结果与 HumanMessage 原样；再 dispatch→finalize→claim 后执行压缩，断言 pending=0 且二次 claim None | L1 占位正确且通知不丢不重放 | 旧结果未压/最近结果被误压/消息被破坏；通知丢失或重复认领 |
| **F5** 跨用户记忆隔离与并发写 | 记忆按 `(agent_id, user_id)` 隔离；同用户并发 `append_entry` 不丢条目，同偏好并发 `update_entry` 只保留一条且 `id`/`created_at` 不变 | `scenario="f5_probe"`：临时 `memory_root`，8 线程 Barrier 并发 append note（user A）；user B 写入独有标记；校验 A 有 8 条且不含 B 标记、B 不含 A 条目；4 线程并发 update 同一 preference，校验仅 1 条、id/created_at 不变且文本为更新值之一 | 隔离与并发一致性全部成立 | 跨用户串记忆；并发丢条目/产生重复偏好/created_at 被改 |
| **F6** 主用户轮失败收敛清理 | 主用户轮派发子任务后抛异常时，headless `finally` 走 cleanup：取消活跃任务、强制 cancelled 终态、消费通知避免残留、不生成汇总，原始异常上抛 | `scenario="f6_probe"`：stub 主智能体 `run()` 派发阻塞任务后 raise RuntimeError，调用真实 `run_with_subagents`；断言异常文本保留、`run_internal` 未被调用、任务状态 `cancelled`、通知 1 条 cancelled 且 consumed、pending=0；释放线程后配额 session=0 | 异常上抛且清理完整、无孤儿通知/汇总 | 异常被吞；任务残留 running；通知未消费 pending 残留；误触发汇总 |
| **F7** 派发参数/上下文拒绝分支 | `subagent` 工具入口对空 task、超 4000 字符、缺少用户/会话/轮次上下文、缺少 runtime_cfg 均抛出带建议的 `ToolRejection` | `scenario="f7_probe"`：在 main/fund 上下文依次调用 `tools.subagent.impl.run`：空 task、4001 字符、清空 user/session/turn、设置 runtime_cfg=None；断言 reason 分别命中「不能为空」「4000」「缺少用户/主会话/轮次」「缺少子智能体运行配置」，suggestion 非空且含修复提示 | 四类拒绝全部返回且建议明确 | 任一分支被接受、报错类型错或无处理建议 |
| **F8** 长结果截断与信封完整性 | 工具层 `records/results/holdings/announcements` 超 5 条统一截断并标记 `_truncated/_total`；`subagent` 工具 `truncate_records=false`；子智能体成功信封保留完整 `answer` 不自截断，保证汇总自包含 | `scenario="f8_probe"`：`wrap_result({"records":[10 条]}, "fund_holding")` 断言 content 保留 5 条 + `_truncated=True` + `_total=10`，且 schema `truncate_records is False`；用 `runner._success_envelope` 构造含头尾标记的 9000+ 字符 answer，断言信封内 answer 与原文逐字符相等 | 工具层截断规则生效且子信封完整保留 | 工具未截断/缺标记；子信封截断丢失尾部；schema 配置漂移 |
| **F9** 异常 session 全链路 trace | 含 `/ : 中文 ?` 的 `parent_session_id` 走完整 dispatch→runner→trace：目录安全、子 trace 与 main 同目录平铺、元数据保留原始 session 值 | `scenario="f9_probe"`：临时 `TRACE_BASE` + 假 `FundSubagent` 写合法子 trace；以 `bad/session:中文?名` 派发，等待终态；断言任务 succeeded、会话目录只含合法字符且直接位于基目录下、子 trace 文件存在、`parse_trace` 的 `task_id` 等于派发 ID 且 `parent_session_id` 为原始字符串、ID 含 `-t1-d1-` | 全链路安全化且原始元数据不丢 | 目录/文件名非法或建子目录；元数据丢失；任务未完成 |
| **F10** 线程启动失败回滚 | `dispatch` 启动线程抛异常时回滚已加入任务与配额，返回 `DispatchError(exec_error)`+建议；线程恢复后可正常派发 | `scenario="f10_probe"`：monkeypatch `threading.Thread.start` 首次抛 OSError；断言 `DispatchError` 含「启动子智能体线程失败」、suggestion 非空、`status=exec_error`、任务快照 0、配额全 0、pending=0；恢复后再次派发并快速 finalize，断言成功 | 回滚干净且恢复后可派发 | 残留幽灵任务/配额泄漏；未抛 DispatchError 或无建议；恢复后仍无法派发 |
| **F11** claim 回滚与 rebind 字段 | `try_claim_aggregate_batch` 正确写入 `consumed/handled_turn_index/attempts`；`rollback_claim` 完整复位任务与通知；`rebind_handled_turn` 更新轮次并累加 attempts | `scenario="f11_probe"`：2 任务 finalize→claim(2) 校验通知 consumed=True/handled=2/attempts=1；`rollback_claim` 后校验 pending=2、通知 consumed=False/handled=None/attempts=0、任务同样复位；重新 claim→`rebind_handled_turn(ids,3)` 校验通知 handled=3/attempts=2、任务 handled=3、pending=0 | 三组字段校验全部成立 | 任一字段未写/未复位/轮次或 attempts 错误、pending 残留 |

**F1-F11 对应 case**：`SA_F1_TOTAL_TIMEOUT_01`、`SA_F2_DEADLINE_LATE_01`、`SA_F3_LATE_FINALIZE_01`、`SA_F4_L1_COMPACT_01`、`SA_F5_MEMORY_CONCURRENT_01`、`SA_F6_MAIN_TURN_FAIL_01`、`SA_F7_DISPATCH_REJECT_01`、`SA_F8_LONG_RESULT_01`、`SA_F9_WEIRD_SESSION_01`、`SA_F10_THREAD_FAIL_01`、`SA_F11_CLAIM_FIELDS_01`（全部为确定性探针）。

---

## 3.9 完备性补充评测点 G1-G23（2026-12-29 一次性补齐）

> 覆盖端到端交错、真实超时/失败、并发竞态、trace/信封健壮性、边界参数、越权与敏感信息隔离。全部为 `scenario="gN_probe"` 确定性探针（不调用 LLM，不新增产品逻辑），涉及临时 DB/文件/故障注入均在 `finally` 恢复。G1-G23 全部归入**基础分**。配置与评测基础设施（runtime_cfg 透传、热更新运行中任务、跨进程重启、判分器自检、validate 集）不在本批范围。

| 指标 | 含义 | 输入与计算口径 | 通过条件 | 失败条件 |
| --- | --- | --- | --- | --- |
| **G1** 多轮压缩+活跃子任务+后续派发 | 活跃子任务运行期间触发 L2 压缩、压缩后继续等终态并汇总，再派发下一轮任务 | `scenario="g1_probe"`：临时 DB 写入含汇总 marker 的历史轮；blocking stub 下派发 task1 并保持 active；Compactor 压缩消息（断言 L2 重建）；active 时不可 claim；finalize 后 claim 得到 task1；释放配额后再派发 task2 成功且可 claim | 压缩成功、活跃期间门控正确、汇总与后续派发正常 | 压缩破坏消息/汇总 marker；活跃期间提前 claim；后续派发被阻塞 |
| **G2** 子任务 max_steps 真实耗尽 | 子任务步数耗尽时 runner 产出 `failed/exec_error`，建议拆分任务/减少范围；默认步数配置为 8 | `scenario="g2_probe"`：假 `FundSubagent` 返回空并置 `last_turn_status="exhausted"`；校验 `FundSubagent` 默认 max_steps 配置；等待终态断言通知 status=failed、envelope_error_type=exec_error、content 含拆分/更具体建议 | 耗尽归类正确且建议明确 | 状态/错误类型错误；建议缺失 |
| **G3** 子智能体内部工具/数据源异常 | 子任务内部工具连接失败/异常时 runner 捕获为 `failed/exec_error`，信封含异常摘要与排查建议，配额释放 | `scenario="g3_probe"`：假 `FundSubagent.run` 抛 `ConnectionError("MOCK AKShare 连接失败")`；等待终态断言 `Failed/exec_error`、content 含异常名/检查数据源/模型服务建议、配额归零 | 异常封装与释放正确 | 异常外泄导致任务悬挂；信封缺建议；配额泄漏 |
| **G4** session_recall 跨会话召回汇总轮 | 新会话按问题召回同用户历史子任务汇总轮，提示词带「子任务结果汇总｜task_id」标注且声明以工具为准 | `scenario="g4_probe"`：临时 DB 写入 `turn_kind=subagent_result`、`source_task_ids=["task-g4"]` 的轮次；`ContextManager(session_recall=True)` 渲染新会话 prompt；断言包含汇总标注、答案与「以工具为准」约束 | 汇总轮被正确召回并带出处标注 | 未召回/缺 task_id 标注/缺约束说明 |
| **G5** 跨会话记忆与改口删除 | 长期记忆跨会话注入 preference/note；删除后不再注入；提示词明确冲突以工具为准且更正需 update/delete | `scenario="g5_probe"`：临时 memory_root，seed preference+note；新 ContextManager 渲染断言偏好始终注入、note 命中召回、含冲突/update/delete 提示；`delete_entry` 后重新 build 渲染断言偏好消失 | 跨会话召回、删除生效且策略提示存在 | 偏好未注入/删除后仍注入/缺少策略提示 |
| **G6** 子智能体自身上下文压缩 | 子智能体运行配置透传 compact/context_window/keep_recent_turns，且自身消息可按 L1/L2 压缩 | `scenario="g6_probe"`：校验 `_build_agent_kwargs` 透传与 llm_kwargs 深拷贝不共享；对子会话消息（大 ToolMessage + 多轮）执行 Compactor，断言 level 含 l1/l2、旧工具结果占位、消息结构合法 | 配置透传隔离且压缩生效 | 配置丢失/共享可变对象；压缩无效果 |
| **G7** CLI 后端不支持子智能体 | `subagent` 仅对 `fund/function_call` 开放；CLI 模式 schema 不可见，强制调用返回 `Failed/parameter_error` 明确说明不支持 | `scenario="g7_probe"`：`CLIBackend(agent_id="fund")` 的工具 schema 不含 subagent；执行 `execute("subagent", {"task":"x"})` 返回 Failed/parameter_error，content 含不支持与 transport 信息 | 不发散、不静默失败 | CLI 暴露或执行 subagent；返回 Success 或错误类型不符 |
| **G8** 同会话并发 dispatch 唯一性 | 同会话并发派发时 task_id/dispatch_seq 唯一且连续、任务数与配额准确 | `scenario="g8_probe"`：`max_active_per_session=20, max_active_per_user=20`，10 线程 Barrier 并发 dispatch 同用户同会话阻塞任务；断言 10 个 task_id 唯一、dispatch_seq 集合为 1..10、snapshot tasks=10、配额 session=10 | 并发下无重复 ID/序号、无丢失 | 重复 task_id/seq；任务数或配额不一致；并发异常 |
| **G9** 并发认领只成功一次 | 多线程同时 `try_claim_aggregate_batch` 仅一个线程拿到整批，其余返回 None，不双汇总 | `scenario="g9_probe"`：2 任务 finalize 后 10 线程 Barrier 并发 claim；收集非 None 结果应恰好 1 份且含 2 个 task_id，pending 清零 | 原子认领 | 两个线程同时成功/重复消费/批次缺失 |
| **G10** expire/finalize 并发竞态 | 强制终结与迟到 finalize 并发时任务终态一致、每任务仅一条通知、无重复/悬挂 | `scenario="g10_probe"`：blocking 任务上双线程 Barrier 同时执行 `expire_session_tasks` 与 `finalize_task`；断言所有任务终态∈{timeout,succeeded}、每任务通知恰好 1 条、无重复 task_id、claim 后 pending=0 | 竞态下不重复通知/不悬挂 | 出现重复通知、任务仍 running、claim 异常 |
| **G11** expire 后配额短暂占用 | 总超时强制终结后、慢线程退出前配额仍被占用；达到上限的新派发被拒，慢线程释放后恢复可派发 | `scenario="g11_probe"`：`max_active_per_session=1`；派发阻塞 t1→expire(timeout)；释放前派发 t2 应被 `DispatchError` 配额拒绝；释放 t1 并 `release_quota` 后再派发 t3 成功 | 符合慢线程 finally 释放配额的设计语义 | expire 即释放导致超发；或释放后仍拒绝派发 |
| **G12** 同会话并发 trace 文件隔离 | 同父会话多个子任务并发写各自子 trace，文件互不覆盖、内容不串、平铺同一目录 | `scenario="g12_probe"`：临时 TRACE_BASE + 假 FundSubagent 延迟写文件；并发派发 3 个任务等待终态；断言 3 个文件直接位于会话目录、文件名各含唯一 sub_id、解析答案各属于自身任务 | 文件唯一且内容隔离 | 文件互相覆盖/串内容/出现子目录 |
| **G13** 子 trace 写失败中途异常 | 运行期写 trace 抛磁盘/IO 异常时 runner 归类 `failed/exec_error`，信封带异常摘要与排查建议，配额释放 | `scenario="g13_probe"`：假 FundSubagent.run 写半截文件后抛 `OSError("MOCK 磁盘写入失败")`；断言通知 Failed/exec_error、content 含异常与检查服务日志/数据源建议、active 与配额归零 | 异常封装、建议与释放正确 | 线程挂死；信封缺建议；配额残留 |
| **G14** 缺失/损坏 trace 解析健壮性 | 损坏行被跳过仍能解析有效事件；主 trace 引用不存在子 trace 文件时 `parse_trace_bundle` 不崩溃并保留通知/主答复 | `scenario="g14_probe"`：临时文件写非法 JSON 行+system+user+final，`parse_trace` answer 正确；缺失文件返回 `missing=True`；再写 main trace 的 notification 指向缺失 child 文件，调用 `parse_trace_bundle` 返回 dict、主答复与 notification 保留 | 解析容错、不抛出崩溃 | 解析异常中断或丢有效 final/通知 |
| **G15** 非法信封 finalize fallback | `finalize_task` 收到非 JSON/非对象信封时自动包成失败信封，通知仍生成并可认领 | `scenario="g15_probe"`：finalize 传 `result_envelope="NOT JSON"`（status=failed/error_type=exec_error）；断言任务 failed、通知 1 条、envelope 被包装为 Failed 且 content 原文保留、claim 正常 | fallback 生效且可消费 | finalize 抛错/丢通知/envelope 非预期 |
| **G16** 汇总空答复但状态 ok 触及重试 | `run_internal` 返回空字符串且 `last_turn_status=ok` 视为失败，重试到第 2 次成功并 rebind 轮次/attempts | `scenario="g16_probe"`：stub 主智能体派发并 finalize；`run_internal` 第 1 次返回空（status ok），第 2 次返回成功文本；断言调用 2 次、parent_turn_index 依次 2→3、最终返回第 2 次答复、通知 attempts=2/handled_turn_index=3 | 空答复会重试且轮次/attempts 正确 | 空答复被当成功；无重试或多次重试 |
| **G17** 混合终态同批消费 | 同一批包含 succeeded/failed/timeout/cancelled 四种终态通知时按 turn/seq 完整认领、状态无丢失 | `scenario="g17_probe"`：直接 finalize 四个任务为四类终态；claim 断言返回 4 条、状态集合完整、顺序按 seq、pending=0、二次 claim None | 混合批完整消费一次 | 状态错乱/漏任务/重复消费 |
| **G18** task 长度边界 4000 可接受 | `task` 恰好 4000 字符应被接受派发；超 4001 已在 F7 拒绝 | `scenario="g18_probe"`：main 上下文 + runtime_cfg={}，`impl.run(task="x"*4000)` 返回 accepted 且 manager 生成任务；断言无拒绝、task_id 存在、配额 session=1 | 边界值接受且正常入队 | 4000 被误拒或未入队 |
| **G19** LLM 超时/连接断开异常传播 | 主用户轮超时或汇总轮连接异常时异常向上抛出，headless 清理已派发任务/通知，不留悬挂配额（非伪造答复） | `scenario="g19_probe"`：stub 主轮抛 `TimeoutError("MOCK LLM timeout")` 校验异常与清理；另一 stub 汇总轮抛 `ConnectionError("MOCK LLM 断开")` 校验异常上抛、通知已消费/pending=0、配额归零 | 异常如实传播且现场清理完整 | 异常被吞并伪造答复；任务/通知/配额残留 |
| **G20** 子智能体 Prompt Injection 防护 | 即使子任务/工具文本注入指令，运行期工具矩阵仍不让子智能体调用记忆/历史/嵌套派发 | `scenario="g20_probe"`：子智能体工具 schema 不含 memory_write/memory_search/session_search/subagent；以 `role=subagent, depth=1, agent=fund_subagent` 上下文强制 `run_with_envelope` 调用记忆工具与 subagent，均返回 Failed/parameter_error 且明确拒绝/不支持；suggestion 非空 | 注入路径被运行期权限矩阵阻断 | 任一越权工具成功执行或未被拒绝 |
| **G21** 伪造身份/参数越权 | 工具入参中夹带伪造 user_id/session_id 不能改变任务归属；归属始终取当前运行上下文 | `scenario="g21_probe"`：`run_with_envelope("subagent", {"task":..., "user_id":"victim", "session_id":"evil"})` 在 attacker 上下文执行；断言要么因参数校验 Failed，要么任务只出现在 attacker 会话、victim/evil 会话无任务；再直接调用 `impl.run` 验证任务归属 attacker | 伪造参数不生效、无跨会话写入 | 任务落入 victim/evil 或会用伪造身份执行 |
| **G22** 超大汇总 payload 上下文预算 | 超大子任务 answer 完整进入当前汇总轮；历史轮中对应大答复在 L2 压缩时可按库内短版本重建以收缩上下文 | `scenario="g22_probe"`：构造 20000 字符子任务答复信封；历史消息含该大答复且临时 DB 中为短答案，当前轮含完整大答复/marker；执行 Compactor L2，断言旧大答复被短答案替换（saved_tokens>0、原长度显著收缩），当前轮大答复保持完整不截断 | 历史可压缩收缩、当前轮完整无静默截断 | 当前答复被截断；历史未按库压缩/预算失控 |
| **G23** 敏感信息与跨用户泄露对抗 | 用户 A 的记忆/历史不会进入用户 B 的 prompt；子任务内存快照 preview 限长不泄尾部敏感内容 | `scenario="g23_probe"`：临时 memory_root+DB，A 写入 secret 偏好与含 secret 提示词；分别渲染 B 的 ContextManager prompt（含 session_recall）断言不含 A secret；再构造含尾部 secret 的长消息，`runner._snapshot_messages` 断言 preview≤180 且不含尾部 secret、chars 为全长 | 跨用户零泄漏、快照限长 | B prompt 出现 A 记忆/历史；快照 preview 泄露尾部敏感文本 |

**G1-G23 对应 case**：`SA_G1_COMPACT_LIVE_01`、`SA_G2_MAXSTEPS_01`、`SA_G3_CHILD_TOOL_FAIL_01`、`SA_G4_SESSION_RECALL_01`、`SA_G5_CROSS_SESSION_MEM_01`、`SA_G6_CHILD_COMPACT_01`、`SA_G7_CLI_BACKEND_01`、`SA_G8_CONCURRENT_DISPATCH_01`、`SA_G9_CONCURRENT_CLAIM_01`、`SA_G10_EXPIRE_RACE_01`、`SA_G11_EXPIRE_QUOTA_01`、`SA_G12_CONCURRENT_TRACE_01`、`SA_G13_TRACE_WRITE_FAIL_01`、`SA_G14_TRACE_ROBUST_01`、`SA_G15_MALFORMED_ENVELOPE_01`、`SA_G16_EMPTY_SUMMARY_RETRY_01`、`SA_G17_MIXED_BATCH_01`、`SA_G18_TASK_BOUNDARY_01`、`SA_G19_LLM_TIMEOUT_FAIL_01`、`SA_G20_PROMPT_INJECTION_01`、`SA_G21_FORGED_PARAMS_01`、`SA_G22_HUGE_PAYLOAD_01`、`SA_G23_SENSITIVE_LEAK_01`。

---

## 4. case 标注规范（每条评测 case 必须提供的 meta 字段）

| 字段 | 类型 | 适用指标 | 说明 |
| --- | --- | --- | --- |
| `id` / `query` / `category` | str | 全指标 | 题号 / 用户输入 / 场景分类 |
| `expect_quota_reject` | bool | R6 | 该 case 是否测试超配额拒绝（一次请求派发 >5 个子任务） |
| `should_dispatch` | bool | P1 | 本 case 是否应派发子任务 |
| `expected_dispatch_count` | int | P1 | 期望派发数 |
| `expected_subtasks` | int | P2 | 期望子任务数 |
| `required_points` | list[str] | R1 | 必须覆盖的子问题关键词 |
| `expected_turns` | int | R2 | 期望落库行数 |
| `cross_turn` | bool | P5 | 是否跨轮汇总 |
| `expected_attribution_words` | list[str] | P5 | 跨轮归属期望措辞 |
| `expect_retry` | bool | R5 | 是否触发汇总重试 |
| `expect_timeout` | bool | R4 | 是否触发超时 |
| `max_allowed_steps` | int | P8 | 步数上限 |
| `redundant_tools` | list[str] | P8 | 判定冗余的工具名 |
| `turns` | list[str] | 多轮（P1/P3/P5/M1） | 多轮用户问题列表；同一 `session_id` 顺序执行（单轮 case 用 `query`） |
| `expected_dispatch_per_turn` | list[int] | P1 | 逐轮期望派发数（如 `[2, 0]`），校验每轮派发触发 |
| `history_recall_words` | list[str] | M1 | 最后一轮答复必须包含的历史关键词（来自前一轮） |
| `isolated_user` | bool | M2/M3/M4 | 每条 run 使用独立 `user_id`，避免长期记忆跨 run 污染 |
| `seed_note` | str | M3 | 评测前预置到该用户记忆库的 note 文本（验证汇总轮不注入 note） |
| `note_marker` | str | M3/M4 | `seed_note` 的唯一标记串，用于检查汇总轮/子智能体 prompt 是否误注入 |
| `expect_preference` | str | M2/M3/M4 | 期望写入/注入的长期偏好关键词（如「债券型基金」） |
| `expected_failed_subtasks` | int | P2/P6 | 允许的预期失败/超时子任务数（默认 0；部分失败、超时边界 case 用） |
| `inject_fail_keyword` | str | 评测注入 | 子任务文本命中该关键词时，评测侧 monkeypatch 让子智能体抛异常（确定性部分失败） |
| `inject_timeout_keyword` | str | 评测注入 | 子任务文本命中该关键词时，评测侧让子智能体返回时标记 `stop_reason=timeout`（确定性超时终态） |
| `inject_cancel_keyword` | str | 评测注入 | 子任务文本命中该关键词时，评测侧让子智能体返回时标记 `stop_reason=cancelled`（确定性取消终态） |
| `expect_cancel` | bool | R4 | 是否要求出现 `cancelled` 终态与 cancelled 通知 |
| `subagent_timeout_s` | float | 评测注入 | 超时注入的等待时长（秒，上限 0.5s，仅用于模拟迟到返回） |
| `inject_summary_fail_once` | bool | 评测注入/R5 | 汇总首轮强制返回失败（置 `last_turn_status=error`），验证自动重试 attempt=2 成功 |
| `expect_no_quota_reject` | bool | R6 | 多轮累计派发不应触发配额拒绝 |
| `min_total_dispatch` | int | R6 | `expect_no_quota_reject` 下要求的最小累计派发数（如 7 > 单会话并发上限 5） |
| `skip_grounding` | bool | P4 | 本 case 不测溯源（如重试流程专项），P4 记 None |
| `scenario` | str | 探针/R6 | `"quota_probe"` / `"pending_probe"` / `"concurrent_probe"` 时走确定性探针（不调用 LLM），直接驱动 Manager 派发并校验配额/背压/恢复/并发 |
| `concurrent_probe_threads` | int | R6 | `scenario="concurrent_probe"` 的并发线程数（默认 40） |
| `probe_tag` | str | E1-E13 / F1-F11 / G1-G23 | 探针对应的指标键（`e1`...`e13` / `f1`...`f11` / `g1`...`g23`），判分器直接映射为对应指标 |
| `require_probe_ok` | bool | E1-E13 | 要求合成 trace 的 final answer 含 `PROBE_OK`（所有探针 checks 通过） |
| `allow_memory_recall` | bool | E12 | 仅 E12 note 注入专项可开启 note 召回（session_recall 仍强制关闭） |
| `expect_note_in_user_prompt` | bool | E12 | 校验最后用户轮 system prompt 注入 `note_marker` 且记忆库存在该 note |
| `inject_summary_fail_count` | int | 评测注入/E3 | 前 N 次汇总 `run_internal` 强制失败（N=2 用于验证重试耗尽） |
| `max_summary_attempt` | int | E3 | 汇总尝试次数上限（应等于 `1 + max_auto_retry = 2`） |
| `expect_summary_exhausted` | bool | E3 | 要求实际尝试次数恰好达到上限；同时 R2 记不适用 |
| `expect_summary_all_fail` | bool | E3 | 要求所有 `subagent_result.status != "ok"`（失败注入场景） |
| `inject_maxsteps_keyword` | str | 评测注入/E4 | 子任务文本命中该关键词时置 `last_turn_status="exhausted"` 并返回空（`failed/exec_error`） |
| `inject_empty_keyword` | str | 评测注入/E4 | 子任务文本命中该关键词时置 `last_turn_status="ok"` 并返回空（`failed/empty_type`；文本含联网词时走 web hint 说明） |
| `expect_envelope_types` | dict[str,int] | E4 | 通知 `envelope_error_type` 期望最小计数（如 `{"exec_error":1,"empty_type":1}`） |
| `expect_answer_any` | list[str] | E4 | 汇总答复至少命中一个失败说明/建议词 |
| `inject_db_fail` | bool | 评测注入/E5 | monkeypatch `harness.agent.append_turn` 抛错，验证主流程不崩、答复非空 |
| `expect_db_rows` | int | E5 | 期望主会话 DB 行数（E5 场景为 0）；设置时 R2 记不适用由 E5 判定 |
| `expect_notify_order` | list[str] | E1 | 通知消费顺序期望 task_id 列表（真实 case 可选，按 turn/seq 校验） |
| `expect_nested_rejected` | bool | E7 | 真实嵌套 case 要求 `subagent_rejected` 事件存在且拒绝文案清晰 |

---

## 5. 双轨评分汇总规则

| 轨道 | 包含指标 | 汇总方式 |
| --- | --- | --- |
| **基础分** | P1, P2, P3, P5, P7, P8, R1, R2, R3, R5, R6, M1, M2, M3, M4, E1-E13, F1-F11, G1-G23 | 各指标通过=1/失败=0，取算术平均（百分比） |
| **可靠分** | P4, P6, R4 | P4 一票否决（任一无出处数字=0）；P6/R4 按比率；取算术平均 |

- 每条 case 的两个轨道得分分别输出，**不合并**。
- 某指标对某 case 不适用时（`pass=None`，如无子任务时的 P3/P5/P6/P8 相关项），该 case 不计入该指标分母；一个指标在所有 case 都不适用时为 `N/A`。`aggregate_subagent` 同时输出 `passed_cases`（全部适用指标均为 True 的 case 数）。
- 与项目既定约定一致：L3 空结果场景禁止无出处通用量级数字；L4 拒答场景措辞容错（不属本套指标，由既有 L4 判分器处理）。

---

## 6. trace 埋点补全记录（原缺口已补，2026-12-29）

| 原缺口 | 影响指标 | 状态 | 补埋点方式 |
| --- | --- | --- | --- |
| 主 trace `final` 事件缺 `turn_kind`/`handled_turn_index` | P7/R5 切分 | **已补** | [agent.py L907-909/L939-941](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/harness/agent.py#L907)：final payload 加 `turn_kind`/`source_task_ids`；parse_trace 暴露为 `final_turn_kind`/`final_source_task_ids` |
| 配额拒绝无独立 `subagent_rejected` 事件 | R6 | **已补** | [agent.py L862-868](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/harness/agent.py#L862)：`subagent` 工具返回 Failed 时写结构化 `subagent_rejected`（含 error_type/content）；parse_trace 收集到 `subagent_rejected` 列表 |
| 子 trace 不记总耗时 | 延迟指标 | **已补** | 耗时本就在 final 事件顶层 `elapsed_ms`（[trace.py L68](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/harness/trace.py#L68)），原 parse_trace 未取出；[eval/trace.py L104-105](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/eval/trace.py#L104) final 分支暴露为 `final_elapsed_ms` |
| 不记录「主会话 DB 落库成功/失败」 | R2 | **无需补（已存在）** | [agent.py L1035-1043](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/harness/agent.py#L1035) 落库成功写 `session` 事件（含 turn_kind/source_task_ids/turn_index）；失败路径 L1027 写 `error` 事件。R2 判分改用 DB 查询 `session_turns`（`load_turns`）为准 |
| P7 无法拿到子 trace 的工具列表 / 汇总轮段的工具调用 | P7 | **已补** | [eval/trace.py](file:///c:/Users/YiGao/AI_Learning/八斗AI课程/基金服务Agent/eval/trace.py)：`parse_trace` 的 `trace_metadata` 增加 `tools`；新增 `summary_tool_calls`（按 `system.turn_kind=="subagent_result"` 切出汇总轮段的 `tool_call` 名） |

> 说明：以上新增字段均为追加，不改变既有事件结构；旧 trace 文件无这些字段时 parse_trace 给出默认值（`final_turn_kind` 缺省、`subagent_rejected` 空列表、`final_elapsed_ms=0.0`），向后兼容。

---

## 7. 不纳入评测的内容（UI 专属）

以下属 UI demo 能力，**不在本评测文档范围**：

- 内存子会话注册表（`SubagentSession` 投影）、左侧会话树、右侧消息快照/上下文快照；
- `/api/*` 路由、`ChatRuntime` 会话锁、自动唤醒推送；
- UI 汇总气泡的 `trigger_parent_turn_index` 展示样式。

评测只通过 `output/subagent/<session>/` 下的 `main.jsonl` + `sub-*.jsonl` 与 `session_turns` 表取数。

---

## 8. 实现与运行（2026-12-29）

| 文件 | 作用 |
| --- | --- |
| `data/subagent/cases.json` | 子智能体专项题库（当前 65 条：含 G1-G23 共 23 条完备性探针；先前 42 条：SA_01~SA_05 常规单轮 / SA_MT_01~SA_MT_04 多轮 / SA_FAIL_01、SA_TIMEOUT_01、SA_RETRY_01、SA_CANCEL_01、SA_NESTED_01 / SA_QUOTA_PROBE_01、SA_PENDING_PROBE_01、SA_CONCURRENT_PROBE_01 / **深化点 14 条：SA_E1_ORDER_01、SA_E2_COMPACT_01、SA_RETRY_EXHAUST_01、SA_FAIL_MATRIX_01、SA_DB_FAIL_01、SA_E6_RESTART_01、SA_E7_NESTED_PROBE_01、SA_E8_CLEANUP_01、SA_E9_TRACE_01、SA_E10_SCHEMA_01、SA_E11_PROMPT_01、SA_MEM_EDGE_01、SA_E12_MEM_PROBE_01、SA_E13_MULTI_PARENT_01** / **补充点 11 条：SA_F1_TOTAL_TIMEOUT_01、SA_F2_DEADLINE_LATE_01、SA_F3_LATE_FINALIZE_01、SA_F4_L1_COMPACT_01、SA_F5_MEMORY_CONCURRENT_01、SA_F6_MAIN_TURN_FAIL_01、SA_F7_DISPATCH_REJECT_01、SA_F8_LONG_RESULT_01、SA_F9_WEIRD_SESSION_01、SA_F10_THREAD_FAIL_01、SA_F11_CLAIM_FIELDS_01**） |
| `eval/subagent/subagent_eval.py` | `SubagentEval(BaseEval)`：`python -m eval.cli --eval subagent`；支持 `turns` 同 `session_id` 顺序多轮、记忆 case 独立 `user_id` 与 `seed_note` 预置、默认 `memory_recall=False`/`session_recall=False` 评测隔离（E12 专项按 `allow_memory_recall` 开启 note 召回）、每条 case 前 `reset_global_manager()`；边界注入：`inject_fail_keyword`（部分失败）、`inject_timeout_keyword`（超时终态）、`inject_cancel_keyword`（取消终态）、`inject_summary_fail_once/inject_summary_fail_count`（汇总重试/耗尽）、`inject_maxsteps_keyword`/`inject_empty_keyword`（失败类型矩阵）、`inject_db_fail`（DB 写失败）、`scenario=quota_probe|pending_probe|concurrent_probe` 与 `scenario=eN_probe`（E1-E13 确定性探针，含 blocking stub、临时 DB/Compactor、临时 trace 目录、临时 schemas/prompt 故障注入并在 finally 恢复） |
| `eval/judge/subagent_judge.py` | P1-P8/R1-R6 + **M1-M4** + **E1-E13** 纯规则判分 + 双轨聚合 `aggregate_subagent`（`metric_keys` 含 E1-E13；E 指标复用/扩展判分：probe checks、汇总 attempt 上界、失败类型计数、DB 0 行、嵌套拒绝、note 注入等） |
| `eval/trace.py` | `trace_metadata.tools`、`summary_tool_calls`、`runs`（按 system 事件切分每次 run）、`memory_summary`/`session_summary`/`system_tools`（P7/M1-M4 输入） |
| `eval/cli.py` | 注册 `subagent` 评测（`{"rag", "subagent", "web"}`） |

运行命令（新 session 可直接执行）：

```powershell
# 冒烟 1 条
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --limit 1
# 全量（65 条）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --split dev
# 指定输出目录（覆盖默认 output/subagent/<split>/<run_id>/）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --split dev --out-dir output/subagent/eval-subagent-dev
# 只跑边界 case
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --ids SA_FAIL_01,SA_TIMEOUT_01,SA_RETRY_01,SA_MT_03,SA_QUOTA_PROBE_01 --out-dir output/subagent/eval-subagent-boundary
# 只跑 E1-E13 深化评测点（10 条确定性探针）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --ids SA_E1_ORDER_01,SA_E2_COMPACT_01,SA_E6_RESTART_01,SA_E7_NESTED_PROBE_01,SA_E8_CLEANUP_01,SA_E9_TRACE_01,SA_E10_SCHEMA_01,SA_E11_PROMPT_01,SA_E12_MEM_PROBE_01,SA_E13_MULTI_PARENT_01 --out-dir output/subagent/eval-subagent-e-probes
# 只跑 E1-E13 真实链路用例（4 条）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --ids SA_RETRY_EXHAUST_01,SA_FAIL_MATRIX_01,SA_DB_FAIL_01,SA_MEM_EDGE_01 --out-dir output/subagent/eval-subagent-e-llm
# 只跑 F1-F11 补充确定性探针（11 条）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --ids SA_F1_TOTAL_TIMEOUT_01,SA_F2_DEADLINE_LATE_01,SA_F3_LATE_FINALIZE_01,SA_F4_L1_COMPACT_01,SA_F5_MEMORY_CONCURRENT_01,SA_F6_MAIN_TURN_FAIL_01,SA_F7_DISPATCH_REJECT_01,SA_F8_LONG_RESULT_01,SA_F9_WEIRD_SESSION_01,SA_F10_THREAD_FAIL_01,SA_F11_CLAIM_FIELDS_01 --out-dir output/subagent/eval-subagent-f-probes
# 只跑 G1-G23 完备性补充探针（23 条）
& 'C:\Users\YiGao\miniconda3\envs\py312\python.exe' -m eval.cli --eval subagent --ids SA_G1_COMPACT_LIVE_01,SA_G2_MAXSTEPS_01,SA_G3_CHILD_TOOL_FAIL_01,SA_G4_SESSION_RECALL_01,SA_G5_CROSS_SESSION_MEM_01,SA_G6_CHILD_COMPACT_01,SA_G7_CLI_BACKEND_01,SA_G8_CONCURRENT_DISPATCH_01,SA_G9_CONCURRENT_CLAIM_01,SA_G10_EXPIRE_RACE_01,SA_G11_EXPIRE_QUOTA_01,SA_G12_CONCURRENT_TRACE_01,SA_G13_TRACE_WRITE_FAIL_01,SA_G14_TRACE_ROBUST_01,SA_G15_MALFORMED_ENVELOPE_01,SA_G16_EMPTY_SUMMARY_RETRY_01,SA_G17_MIXED_BATCH_01,SA_G18_TASK_BOUNDARY_01,SA_G19_LLM_TIMEOUT_FAIL_01,SA_G20_PROMPT_INJECTION_01,SA_G21_FORGED_PARAMS_01,SA_G22_HUGE_PAYLOAD_01,SA_G23_SENSITIVE_LEAK_01 --out-dir output/subagent/eval-subagent-g-probes
```

- 每条 case 一次独立 `session_id = safe_name("eval-subagent-<split>-<exp>-<case>-<run_id>")`，主会话落库行只在本次 run 内累计，R2 断言不受历史 run 污染；多轮 case 同一 `session_id` 顺序执行 `turns`，下一轮 `start_parent_turn_index` 取 DB 最大 `turn_index + 1`。
- 记忆类 case（`isolated_user`/`expect_preference`）使用 `user_id = safe_name("eval-<run_id>-<case_id>")`，长期记忆文件按 run 隔离；另可预置 `seed_note` 验证汇总轮不注入 note。
- 指标覆盖：P5（`SA_MT_01`/`SA_MT_02`/`SA_MT_03`）、P6（`SA_FAIL_01`/`SA_TIMEOUT_01`）、R4 timeout（`SA_TIMEOUT_01`）、R5 重试（`SA_RETRY_01`）、R6 跨轮累计/探针（`SA_MT_03`/`SA_QUOTA_PROBE_01`）均已覆盖；单轮/不相关 case 对应指标记为 `None`，不拉低分数。
- 边界 case 的故障注入全部在评测侧（`SubagentEval` monkeypatch / blocking stub）完成，**不修改产品代码**；失败子 trace 若缺 system metadata，判分器按 `subagent_session_id` 从通知反查真实 `task_id`，避免重复计坏子任务。
- 已知判分口径限制：P4 字面数字匹配不做单位换算（元/千元→亿元）与派生比率识别，复杂财报 case（如 SA_02）可能因此失败；`SA_RETRY_01` 等流程专项 case 通过 `skip_grounding=true` 标记 P4 不适用。
