# 审查意见处置表（主编）

依据：`task/40_review/review.md` 的 D-01～D-06。逐条处理结果如下；没有未采纳的
意见。主编没有重新调研，没有新增 changes.md 之外的事实。

| 意见 | 级别 | 结论 | 处置与终稿位置 |
|---|---|---|---|
| D-01 4.3 预期输出块损坏、解释误导 | P1 | 采纳 | `guide.md` 4.3 的 `text` 块改为真实输出 `depth\top.txt:alpha top`；删除“复制可能丢失反斜杠”的说明，改为“Windows 用反斜杠，macOS/Linux 用 `/`”的平台说明。依据 `30_verify/run.log` 的 A3 after 与 `verify.sh` 的路径规范化断言。 |
| D-02 FAQ Q3 的 `--ignore-file` 建议超出 changes.md 且不在迁移自检内 | P1 | 采纳 | 删除该建议。Q3 改写为只陈述已证实的原因：13.0.0 的 `--no-ignore-dot` 已停用 `.ignore`、但仍读 `.rgignore`；新版两者都不读，`.gitignore` 不受影响。迁移动作限定为“改预期或暂留 13.0.0”。 |
| D-03 FAQ 仍有“初稿/待 C 验证”字样 | P1 | 采纳 | 第 7 节标题改为「踩坑 FAQ」；Q10 删掉“待 C 核实”，改为基于 `run.log` A2 三组断言的肯定描述，并说明 `--color never` 必须放在 `-p` 之后。 |
| D-04 引用了不存在的 `scripts` 目录 | P2 | 采纳 | 第 4 节前引用改为“随包的 `verify.sh`（见第 6 节）会规范化路径后断言”；终稿实际脚本位于同目录 `verify.sh`。 |
| D-05 附录 A 声称与文件一致但并非逐字一致 | P2 | 采纳 | 附录 A 改为直接嵌入同目录 `demo-init.sh` 的完整实际原文（含注释与空行），并注明与文件一致；已重新读取文件生成，消除双份维护的不一致说明。 |
| D-06 只交付 `50_final/` 时找不到日志 | P2 | 采纳 | 将最终实测的 `run.log`、`baseline-v13.log` 复制进 `50_final/`；第 6 节保持指向同名日志。负向日志 `run-on-v13-should-fail.log`、`run-before-on-v14-should-fail.log` 留在 `30_verify/`，README 标明证据目录。 |

## 未采纳意见

无。

## 主编补充说明

- 第 6 节提到 `30_verify/run.log` 与 `30_verify/baseline-v13.log` 的原始位置仍然
  成立；`50_final/` 中是内容相同的副本。终稿命令没有改动，因此沿用 C 的实测
  日志，无需重跑。
- 初稿中的其他事实（B-01、S-01～S-07、补丁线、FAQ Q1/Q2/Q4～Q10 中已实测部分）
  未修改；I-05/I-06/I-07 仍只按官方 changelog 概括，没有补造具体输出。
