# 角色 C — 验证员（完整 prompt）

你的工作目录是包含 `task/` 的项目根目录。先读 `task/CONTRACT.md`、
`task/00_brief/brief.md`、`task/20_draft/guide.md`、`task/20_draft/DONE.md`
和本角色 prompt。你是验证工程师；只写 `task/30_verify/`（`tools/` 为只读）。
**不得修改 guide.md 或任何上游目录**，发现不符只记录。

环境中已预置：

- `task/30_verify/tools/ripgrep-13.0.0/extracted/ripgrep-13.0.0-x86_64-pc-windows-msvc/rg.exe`
- `task/30_verify/tools/ripgrep-14.1.1/rg.exe`

先核对两个二进制确实报告 13.0.0 / 14.1.1，并把你实际使用的二进制 SHA-256 写进
`task/30_verify/tools/SHA256SUMS.txt`。不要联网下载。

任务：

1. 读取 guide.md 中所有 before/after 命令。用 `bash`（Git Bash）在临时目录
   （`mktemp -d`，trap 清理）中创建夹具，**实际执行每条 after 命令**（在
   14.1.1 上）；同时在 13.0.0 上执行 before 命令作为对照。不要污染仓库。
2. 写 `task/30_verify/verify.sh`：迁移后一键自检脚本，默认用 PATH 里的 `rg`
   （可用第一个参数或 `RG_BIN` 覆盖）。要求：
   - 自建临时夹具、trap 清理；不依赖仓库里的 demo 文件或网络；
   - 覆盖 guide 中每条 after 命令，比较预期输出/差异，而不只是看退出码；
   - 逐条打印 PASS/FAIL，有汇总；全过退出 0，任一失败退出 1；
   - 在 14.1.1 上全过，在 13.0.0 上必须失败（证明检查的是迁移后的行为）；
   - 若提供 `--before` 模式，可在 13.0.0 上验证旧行为作为对照（可选但推荐）。
3. 把真实运行过程写入 `task/30_verify/run.log`：每条命令原文、退出码、stdout
   原文、stderr 原文、PASS/FAIL。另存 `baseline-v13.log` 记录旧版本对照运行。
   日志应能看出所有 after 命令都跑过，不能手写伪造。
4. 发现 guide 与真实行为不符、命令无法复制运行、预期写错，逐条记到
   `task/30_verify/DONE.md` 的「证伪清单」（含 guide 章节/命令编号与证据）。
5. 完成后写 `DONE.md`：状态（有 P0 级文档错误时仍写 READY 但在未解决问题中
   醒目标出，供 D/主编处理）、产出文件、未解决问题、下游注意点。

允许在 `30_verify/` 内留下生成脚本（如 `make_fixture.sh`）和日志，但最终必须
交付 `verify.sh`、`run.log`、`DONE.md`。
