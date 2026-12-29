# 交付说明：ripgrep 13.0.0 → 14.1.1 可执行迁移指南

## 交付清单（`task/50_final/`）

| 文件 | 用途 |
|---|---|
| `guide.md` | 终稿：摘要、带出处变更清单、6 组 before/after、迁移步骤、自检用法、10 条 FAQ、夹具脚本附录 |
| `verify.sh` | 迁移后一键自检脚本（与 `30_verify/verify.sh` 同一份实测版本） |
| `demo-init.sh` | 生成指南 6 组命令所用夹具；不依赖 git、不联网 |
| `run.log` | 14.1.1 默认 after 模式的真实 stdout+stderr：**28 passed / 0 failed，exit 0** |
| `baseline-v13.log` | 13.0.0 跑 `--before` 的旧行为对照：**18 passed / 0 failed，exit 0** |
| `decisions.md` | 对 D-01～D-06 的逐条处置（全部采纳，无未采纳） |
| `DONE.md` | 主编角色完成标记 |

上游审计材料在 `task/` 其余目录：`CONTRACT.md`、`prompts/`（5 个完整角色
prompt + 派发话术）、`00_brief/`、`10_research/`（含官方 changelog 快照）、
`20_draft/`、`30_verify/`（含负向日志与工具校验和）、`40_review/`。
要复现证据，请保留整个 `task/` 目录。

## 最短使用步骤

在项目根目录（包含 `task/` 的那一层），Windows 用 Git Bash：

```bash
# 1) 一键自检：不传路径时用 PATH 里的 rg（应为 14.1.1）
bash task/50_final/verify.sh
# 本交付自带的 14.1.1 二进制（Windows x86_64 MSVC）：
bash task/50_final/verify.sh task/30_verify/tools/ripgrep-14.1.1/rg.exe

# 2) 可选：旧版行为对照（应全过，但只在 --before 模式下）
bash task/50_final/verify.sh --before task/30_verify/tools/ripgrep-13.0.0/extracted/ripgrep-13.0.0-x86_64-pc-windows-msvc/rg.exe

# 3) 阅读终稿 task/50_final/guide.md；想亲手复现对照命令时：
cd task/50_final
bash demo-init.sh
cd rg-migration-demo
rg --no-config --color never -B1 -A2 alpha context.txt
```

`verify.sh` 退出码：0 = 当前模式全部断言通过；1 = 有失败；2 = 用法错误或 rg
不可执行。脚本用 `mktemp -d` 建临时夹具并 `trap` 清理，不写仓库、不读
`demo-init.sh` 或用户配置。

## 验收标准逐项核对（对应 `task/CONTRACT.md` 第 5 节）

- [x] `10_research/sources.md` 每条变更有可点击官方出处并带快照行号。
  证据：该文件的「逐条变更 → 出处」表覆盖 B-01、S-01～S-07、I-01～I-09 与每个
  补丁版本；快照 SHA-256 也写在文件顶部。
- [x] `20_draft/guide.md` before/after ≥5 组且无编造。
  证据：§4.1～§4.6 共 6 组；`30_verify/DONE.md` 的覆盖矩阵与 `run.log`。终稿
  `50_final/guide.md` 只按审查意见删改未证实建议，没有新增事实。
- [x] `30_verify/run.log` 显示所有 after 命令实际跑过。
  证据：`run.log` 含 11 次 after 命令/备选的实际调用（A1、A1-alt1、A1-alt2、
  A2、A2-alt1、A2-alt2、A3、A4、A5、A6、A6-alt），每次都有命令原文、exit、
  stdout 原文、stderr 原文和 PASS/FAIL；汇总 28 passed / 0 failed。
- [x] `30_verify/verify.sh` 在 14.1.1 退出 0，在 13.0.0 退出非 0。
  证据：`run.log` 28/0 exit 0；`30_verify/run-on-v13-should-fail.log` 为
  20 passed / 8 failed、exit 1；旧版对照 `baseline-v13.log` 18/0 exit 0。
- [x] `40_review/review.md` 按 P0/P1/P2 分级并给修改建议。
  证据：0 个 P0、3 个 P1（D-01～D-03）、3 个 P2（D-04～D-06），每条有位置、
  证据、建议。
- [x] `50_final/decisions.md` 覆盖每条意见，未采纳有理由。
  证据：D-01～D-06 全部「采纳」并给出终稿位置；「未采纳意见：无」。
- [x] `50_final/guide.md`、`decisions.md`、`README.md` 齐全。
  证据：本目录文件清单。
- [x] 每个编号目录（含 `00_brief`、`50_final`）都有 `DONE.md` 且为 `状态: READY`。
  证据：见 `00_brief`、`10_research`、`20_draft`、`30_verify`、`40_review`、
  `50_final` 的同名文件；主 Agent 最后逐目录复核。
- [x] 角色没有越界写入，上游产物保持可审计。
  证据：`10_research/` 只有调研交付与官方快照；`20_draft/` 只有指南与夹具脚本；
  `30_verify/` 只有验证脚本、日志、工具；`40_review/` 只有审查与 DONE；
  `50_final/` 由主编汇总，未回写上游。临时 `_probe/` 工作目录已删除。

## 已知限制

- 实测环境：Windows（Git Bash、ripgrep 官方 x86_64-pc-windows-msvc 二进制）。
  macOS/Linux/WSL 的命令写法相同，但未在本次环境中实跑；正文只对路径分隔符
  给出平台说明，没有声称其他平台已实测。
- 工具目录附的是 Windows x64 二进制与官方 14.1.1 zip，校验值见
  `30_verify/tools/SHA256SUMS.txt`；其他平台请用对应官方 release 资产替换后
  `bash verify.sh /path/to/rg`。脚本只需 bash，不依赖网络。
- 自检覆盖的是本指南列出并实测的 6 组行为变化与其备选写法，不是对 ripgrep
  所有 flag/正则语义的形式化验证。复杂正则仍应按 S-07 跑自己的回归用例。
- `I-05`（NUL 报错文本）、`I-06`（help 具体布局）、`I-07`（具体类型集合）只按
  官方 changelog 概括，没有在指南里编造具体输出，也不在 `verify.sh` 断言内。
- 完整复现负向日志（约 3 KB 的 `run-on-v13-should-fail.log`、
  `run-before-on-v14-should-fail.log`）和官方工具保留在 `task/30_verify/`；
  `50_final/` 只复制正式 `run.log`、`baseline-v13.log` 两份主证据。
