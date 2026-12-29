# DONE — 验证工程师 C
- 状态: READY
- 产出文件: verify.sh、run.log、baseline-v13.log、run-on-v13-should-fail.log、run-before-on-v14-should-fail.log、tools/SHA256SUMS.txt、DONE.md
- 未解决问题: 有 3 处初稿文档问题（见下），已在证伪清单列证据，交 D 定级、主编在终稿修正；不影响验证脚本本身。
- 需要下游注意的点: 正式日志以 run.log（14.1.1，28 passed / 0 failed，exit 0）和 baseline-v13.log（13.0.0 --before，18 passed / 0 failed，exit 0）为准；默认 after 模式拿 13.0.0 跑会失败（20 passed / 8 failed，exit 1），证明脚本确实在检查新行为。命令输出路径在 Windows 是反斜杠，脚本断言时规范化，显示日志保持原文。`-p` 会覆盖前面写的 `--color never`，必须把 `--color never` 放在 `-p` 后面；初稿正文的命令顺序是正确的。

## 实际运行记录

| 运行 | 二进制 | 模式 | 结果 | 日志 |
|---|---|---|---|---|
| 迁移后自检 | 14.1.1 | after（默认） | exit 0，28 passed / 0 failed | `run.log` |
| 旧行为对照 | 13.0.0 | --before | exit 0，18 passed / 0 failed | `baseline-v13.log` |
| 负向检查 | 13.0.0 | after（默认） | exit 1，20 passed / 8 failed | `run-on-v13-should-fail.log` |
| 反向负向检查 | 14.1.1 | --before | exit 1，13 passed / 5 failed | `run-before-on-v14-should-fail.log` |

所有日志都是 `bash verify.sh ...` 的原始 stdout+stderr 重定向，未手工编辑。
夹具由脚本在 `mktemp -d` 里现场创建并在退出时删除，不读取仓库内的 demo 文件。
本次没有修改 `20_draft/guide.md` 或任何上游目录。

## 覆盖矩阵（after 命令与断言）

| 指南小节 | 实际执行的命令（均在 14.1.1） | 断言 | 运行结果 |
|---|---|---|---|
| 4.1 B-01 | `rg --no-config --color never -B1 -A2 alpha context.txt` | stdout 精确等于 1–7 行 | PASS |
| 4.1 备选 | `rg ... -A2 alpha context.txt` | stdout 精确为旧式 1–3 / `--` / 5–7 行 | PASS |
| 4.1 原命令新语义 | `rg ... -C1 -A2 alpha context.txt` | stdout 精确等于 1–7 行 | PASS |
| 4.2 S-01 | `rg --no-config -p --color never alpha pretty.txt` | stdout 精确 `1:alpha first` / `3:alpha second`，无 ANSI | PASS |
| 4.2 备选 | `rg --no-config -p --color never --no-line-number alpha pretty.txt` | stdout 精确为不带行号的两行 | PASS |
| 4.2 原顺序新语义 | `rg --no-config --no-line-number -p --color never alpha pretty.txt` | stdout 精确带行号两行 | PASS |
| 4.3 I-01 | `rg --no-config --color never -d 1 alpha depth` | stdout（规范化路径）精确 `depth/top.txt:alpha top` | PASS |
| 4.4 S-02 | `rg --no-config --color never --no-ignore-dot --sort path -l alpha dotdemo` | stdout 精确三行：ignored-by-dot、ignored-by-rg、visible | PASS |
| 4.5 S-03 | `rg --no-config --color never --trim -M 10 alpha long.txt` | stdout 精确 `alpha` | PASS |
| 4.6 S-04 | `rg --no-config --color never --no-ignore --ignore-vcs --sort path -l alpha gitdemo` | stdout 精确三行：dotignored、keep、rgignored | PASS |
| 4.6 备选 | `rg --no-config --color never --no-ignore --sort path -l alpha gitdemo` | stdout 精确四行（含 gitignored） | PASS |

所有命令退出码均为 0、stderr 为空；断言失败时脚本会同时打印 expected 与 actual。

## 证伪清单（初稿与真实行为不符 / 需主编修正）

1. **初稿 4.3 的预期输出写坏了。** 初稿代码块写成 `depth<TAB>op.txt:alpha top`
   并附“复制可能丢失反斜杠”的说明。真实 14.1.1 输出为
   `depth\top.txt:alpha top`（`\t` 是目录与文件名之间的反斜杠，不是制表符）。
   证据：`run.log` 的 `A3 after` stdout 原文。修改建议：删除那段解释，直接把
   `text` 代码块写成 `depth\top.txt:alpha top`，并在 4 节前注明 Windows 用 `\`、
   POSIX 用 `/`。D 建议至少 P1（用户会以为输出丢了字符）。
2. **初稿 4 节开头写“`scripts` 中的 `verify.sh`”。** 交付里没有 `scripts/` 目录，
   实际脚本是 `30_verify/verify.sh`，终稿会复制到 `50_final/verify.sh`。
   建议主编在终稿统一为“随包的 `verify.sh`”。D 可定 P2。
3. **初稿 FAQ Q3 的 `--ignore-file` 建议不在 changes.md 的事实范围内。**
   我额外实测：在 14.1.1 夹具下
   `rg --no-config --color never --no-ignore-dot --ignore-file dotdemo/.rgignore --sort path -l alpha dotdemo`
   只返回 `ignored-by-dot.txt` 与 `visible.txt`（说明显式 ignore-file 仍然生效，
   命令退出 0、stderr 空）；但这条不是 13→14 的变更事实，也没进检查脚本的
   迁移后断言。建议主编或在终稿删掉该建议，或只保留“想保留旧行为就先留在
   13.0.0”这一类不引入新事实的说法。D 可定 P2；不要把它写成已由 changelog 证实。
4. **初稿 FAQ 标题/正文仍有“初稿”“待 C 验证”字样（Q10、节标题）。**
   实测 Q10 所述为真：`-p` 在 `--color never` 之前会把颜色重新打开，后置
   `--color never` 才能得到无 ANSI 的纯文本；`run.log` 的 A2 三组断言可见。
   终稿应删掉“待 C 验证”和“初稿”字样。D 可定 P2。
5. **初稿附录 A 声称“与文件一致”，但不是逐字一致**（省略了真实脚本里的注释与
   分组空行）。实际文件 `20_draft/demo-init.sh` 语法与夹具输出正常（我在
   Git Bash 实跑过）；为避免双份维护，建议终稿附录直接说明“完整脚本见
   50_final/demo-init.sh”，或贴真实文件全文。D 可定 P2。

## 未验证 / 不要写成事实

- I-05（搜索 NUL 报错的具体 stderr 文本）、I-06 `--help` 文本、I-07 文件类型集合
  未做命令级实测；终稿只能引用 changelog 的概括，不能编具体输出。
- 未对所有 regex 做等价性穷举；只确认官方 14.1.1 修复 #2884 与官方“通常无感”
  的表述。终稿不得声称“所有正则完全兼容”。
