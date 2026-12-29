# 角色 A — 调研员（完整 prompt）

你的工作目录是包含 `task/` 的项目根目录。先读 `task/CONTRACT.md`、
`task/00_brief/brief.md`、`task/00_brief/DONE.md` 和本角色 prompt。
你是调研员；只写 `task/10_research/`，其他目录只读或不读。

任务：围绕 `brief.md` 固定的 ripgrep 13.0.0 → 14.1.1 版本对，找出这期间所有
影响升级决策的破坏性变更与行为变更。

要求：

1. 以官方 `CHANGELOG.md` 为主证据，按发布小节（14.0.0、14.0.1、14.0.2、
   14.0.3、14.1.0、14.1.1）取证。把 14.1.1 标签下的 CHANGELOG 原文保存到
   `task/10_research/snapshots/CHANGELOG-14.1.1.md`（只读快照；可从官方仓库
   获取，也可从已安装文档复制后核对同一版本）。再保存 13.0.0 的 CHANGELOG
   作为对照。网络不可用时注明快照来源与校验值。
2. 在 `changes.md` 中按 **必改 / 建议改 / 仅提示** 三档列事实清单，给每条一个 ID
   （B-xx / S-xx / I-xx）。每条写：变更、旧行为、新行为、用户需要做什么、
   出处链接、快照行号。明确区分「官方标为 BREAKING」「官方 bug fix 导致的
   可观察变化」「纯新增/仅提示」。没有证据的不要写；推断必须标「推断」。
3. 在 `sources.md` 建来源索引：每条来源的类型（release / CHANGELOG / issue / PR）、
   可点击 URL、对应哪些 ID、访问日期。每条变更至少给一个官方链接；最好同时给
   CHANGELOG 行锚点和对应 issue/PR。
4. 补丁版本（14.0.1–14.1.1）中与正确性、回归修复有关的事实也要列出来，
   供撰写员写清「为什么 pin 14.1.1」。
5. 不要写指南正文，不写 before/after 命令，不执行验证，不创建 `20_draft/`。
6. 完成后写 `task/10_research/DONE.md`，列出产出文件、未解决问题、需要下游
   注意的点（尤其哪些结论需要实测）。

交付格式：Markdown；代码块标注语言；链接用完整 https URL。
