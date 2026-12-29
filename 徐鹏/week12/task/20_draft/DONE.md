# DONE — 撰写员 B（20_draft）
- 状态: READY
- 产出文件: guide.md、demo-init.sh、DONE.md
- 未解决问题: 初稿等待验证与审查。已知 4.3 的预期输出块/说明需要修正；FAQ Q3 的 `--ignore-file` 建议超出 changes.md 证据范围；FAQ 仍带“初稿/待 C 验证”字样；附录脚本与文件未逐字同步。这些已由 C/D 记录，交主编在 50_final 收口。
- 需要下游注意的点: C 请实测全部 before/after 及备选命令，重点核对 `-p` 必须放在 `--color never` 之前、Windows 路径反斜杠、`--no-ignore-dot` 对 `.ignore` 与 `.rgignore` 的差异；本角色没有读或修改 30_verify 的结果。

## 需要 C 验证的清单

| 位置 | 待验证点 | 初稿预期 |
|---|---|---|
| 4.1 before/after | 13.0.0 `-C1 -A2` 是否缺 line4；14.1.1 `-B1 -A2` 是否显示 1–7 行 | 见初稿代码块 |
| 4.2 | 旧版 `--no-line-number -p` 无行号；新版 `-p` 有行号；`--color never` 位置 | 见 Q10 与代码块 |
| 4.3 | 新版 `-d 1` 是 `--max-depth` 别名；旧版是否报错；实际路径分隔符 | 仅搜直接子文件 |
| 4.4 | 旧版 `--no-ignore-dot` 是否仍遵循 `.rgignore`；新版是否两者都不读 | 旧 2 文件，新 3 文件 |
| 4.5 | 旧版是否省略带 10 空格前缀的 `alpha`；新版是否 trim 后输出 `alpha` | 旧省略，新 `alpha` |
| 4.6 | 旧版组合是否四文件全出；新版是否只排除 `.gitignore` 的 `gitignored.txt` | 旧 4 行，新 3 行 |
| 4.2/Q10 | `-p` 后的 `--color never` 是否保证无 ANSI | 无颜色控制符 |
