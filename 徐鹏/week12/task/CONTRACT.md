# 任务契约：可执行的 ripgrep 迁移指南（手工 subagent 编排）

## 0. 一句话

不用编排框架，只用「固定目录 + 固定文件名 + DONE.md 闸门」把一次技术写作拆成
调研 → 撰写 → 验证 → 审查 → 主编收口五个可交接的角色。

> 契约靠参与者自觉执行，是协作约定，不是操作系统安全边界。本包不使用
> Harness 的 Subagent/Workflow 派发能力，也不依赖任何 agent 框架。

## 1. 路径与工作目录

- 所有命令和路径都相对于**项目根目录**（包含 `task/` 的那一层）书写。
- 子任务的工作目录是项目根目录，不是 `task/` 内部。
- 共享目录只有 `task/`；唯一允许的写入位置见第 2 节。

## 2. 角色、读取范围、写入范围

| 角色 | prompt | 只读输入 | 只写输出 |
|---|---|---|---|
| 主 Agent（lead） | — | 全部 | `CONTRACT.md`、`prompts/`、`00_brief/`、`50_final/` |
| A 调研员 | `prompts/01_researcher.md` | `CONTRACT.md`、自己的 prompt、`00_brief/` | `10_research/` |
| B 撰写员 | `prompts/02_writer.md` | `CONTRACT.md`、自己的 prompt、`00_brief/`、`10_research/` | `20_draft/` |
| C 验证员 | `prompts/03_verifier.md` | `CONTRACT.md`、自己的 prompt、`00_brief/`、`20_draft/`、`30_verify/tools/`（主 Agent 预置的只读工具） | `30_verify/`（`tools/` 只读） |
| D 审查员 | `prompts/04_reviewer.md` | `CONTRACT.md`、自己的 prompt、`00_brief/`、`10_research/`、`20_draft/`、`30_verify/` | `40_review/` |
| E 主编 | `prompts/05_editor.md` | `CONTRACT.md`、自己的 prompt、`00_brief/`、`10_research/`、`20_draft/`、`30_verify/`、`40_review/` | `50_final/` |

规则：

1. **一个角色只写自己编号的目录**，不得修正上游产物。发现上游有错，写进自己的
   `DONE.md` 或审查意见，由主 Agent 决定是否让上游重做。
2. 读取默认只到上一个编号目录；仅两处已声明的例外：D 为了核对事实可读
   `10_research/`，E 为了汇总可读全部上游。不得引用自己没读过的文件内容。
3. 角色完成时在**自己的目录**写 `DONE.md`。主 Agent 看到 `DONE.md` 且其中
   `状态: READY` 才派发下游；`状态: BLOCKED` 时不越过闸门。
4. 重试只重发同一个 prompt；先清空该角色的编号目录再重跑（`30_verify/tools/`
   是只读工具，不删）。

## 3. 固定产物

| 目录 | 必交文件 | 内容 |
|---|---|---|
| `00_brief/` | `brief.md`、`DONE.md` | 选题、版本对、读者、验收标准、环境约定 |
| `10_research/` | `changes.md`、`sources.md`、`DONE.md` | 带出处、带分档的变更事实清单 |
| `20_draft/` | `guide.md`、`DONE.md` | 指定结构的指南初稿、待验证点 |
| `30_verify/` | `verify.sh`、`run.log`、`DONE.md` | 一键自检脚本、实际运行日志、证伪清单 |
| `40_review/` | `review.md`、`DONE.md` | P0/P1/P2 问题与逐项评分 |
| `50_final/` | `guide.md`、`decisions.md`、`README.md`、`DONE.md` | 终稿、意见处置表、交付清单 |

补充约束：

- 除 `30_verify/tools/` 下的官方二进制与 `10_research/snapshots/` 下的原文快照外，
  不提交临时探测文件；提交前删掉 `_probe/` 之类工作目录。
- 本项目角色撰写的 Markdown 中每个代码块必须标注语言（如 `bash`、`text`、
  `powershell`）。上游原文快照（`10_research/snapshots/`）和工具解压自带的
  官方文档保持原样，不改写，也不受此格式约束。
- 事实必须能追到链接；无来源的推断要显式标成「推断」或移出正文。
- `before/after` 命令必须是可直接复制的真实命令，不写伪代码、不省略参数。
- `DONE.md` 统一格式（第一行标题可改）：

```markdown
# DONE — <角色>
- 状态: READY
- 产出文件: <相对路径列表>
- 未解决问题: <没有就写“无”>
- 需要下游注意的点: <具体事项>
```

## 4. 派发节奏（状态全在文件系统）

```text
lead 写 00_brief 并等它 DONE
  └─ A 调研 → 等 10_research/DONE.md: READY
       └─ B 撰写 → 等 20_draft/DONE.md: READY
            ├─ C 验证 → 等 30_verify/DONE.md: READY
            └─ （B 阻塞 C 的执行；C 的环境准备可与 B 并行）
                 └─ D 审查 → 等 40_review/DONE.md: READY
                      └─ E 主编 → 50_final/（终稿 + decisions + README + DONE）
```

主 Agent 的闸门检查（PowerShell，项目根目录）：

```powershell
Get-ChildItem task -Directory | ForEach-Object {
  $d = Join-Path $_.FullName 'DONE.md'
  "{0,-14} {1}" -f $_.Name, $(if (Test-Path $d) { (Select-String -Path $d -Pattern '^\- 状态:' | Select-Object -First 1).Line } else { 'MISSING DONE.md' })
}
```

## 5. 全局验收标准（主 Agent 收口时逐项核对）

- [ ] `10_research/sources.md` 每条变更都有可点击的官方出处，并标注快照行号
- [ ] `20_draft/guide.md` 至少 5 组 before/after，未出现 `changes.md` 之外的“事实”
- [ ] `30_verify/run.log` 显示每条 after 命令都实际执行过，含退出码和原始输出
- [ ] `30_verify/verify.sh` 在 14.1.1 上退出 0，在 13.0.0 上退出非 0
- [ ] `40_review/review.md` 问题按 P0/P1/P2 分级并给出修改建议
- [ ] `50_final/decisions.md` 覆盖每条 P0/P1/P2，未采纳的写明理由
- [ ] `50_final/guide.md`、`decisions.md`、`README.md` 齐全
- [ ] 每个编号目录（含 `00_brief`、`50_final`）都有 `DONE.md`
- [ ] 所有角色都没有越界写入；上游原始产物保持可审计
