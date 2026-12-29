# 手工派发话术与闸门

把下面每个 prompt 文件**整份**作为对应 subagent 的第一条消息。工作目录固定为
包含 `task/` 的项目根目录。不要给子 agent 传本文件之外的其他角色目录；它的
prompt 里已经写清能读什么、能写什么。

## 派发顺序

1. 主 Agent 先写 `task/00_brief/`，再派发 **A**（`prompts/01_researcher.md`）。
2. 只有看到 `task/10_research/DONE.md` 且 `状态: READY` 才派发 **B**
   （`prompts/02_writer.md`）。
3. B 落盘 `20_draft/guide.md` 且 `20_draft/DONE.md` 为 READY 后，派发 **C**
   （`prompts/03_verifier.md`）。C 的执行以 guide.md 已存在为前提；如要并行，
   只允许先做环境准备，不得改稿，也不得拿旧稿跑分。
4. 看到 `30_verify/DONE.md` 为 READY 后派发 **D**
   （`prompts/04_reviewer.md`）。
5. 看到 `40_review/DONE.md` 为 READY 后派发 **E**
   （`prompts/05_editor.md`）。E 不重新调研，只依据已有证据收口。

## 闸门命令（项目根目录，PowerShell）

```powershell
function Wait-RoleReady([string]$Dir) {
  $f = Join-Path $Dir 'DONE.md'
  if (-not (Test-Path $f)) { throw "闸门未过：$f 不存在" }
  $line = Select-String -Path $f -Pattern '^\- 状态:' | Select-Object -First 1
  if (-not $line -or $line.Line -notmatch 'READY') { throw "闸门未过：$f 不是 READY" }
  "闸门通过：$f → $($line.Line)"
}
```

## 重试

同一角色失败时重发同一条 prompt；先确认并清空该角色的编号输出目录
（`30_verify/tools/` 与 `10_research/snapshots/` 除外），再重跑。不要给重试的
agent 增加其他角色的目录作为输入。

## 为什么不需要框架

- 状态：`DONE.md` + `状态: READY`，不靠内存里的任务树。
- 依赖：目录编号即拓扑顺序，主 Agent 按闸门逐个派发。
- 隔离：`CONTRACT.md` 约定读写边界（约定，不是权限系统）。
- 重试：清空自己的输出目录，重发同一 prompt。
