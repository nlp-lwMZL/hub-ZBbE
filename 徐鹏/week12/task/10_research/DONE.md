# DONE — 调研员 A
- 状态: READY
- 产出文件: changes.md、sources.md、snapshots/CHANGELOG-14.1.1.md、snapshots/CHANGELOG-13.0.0.md、DONE.md
- 未解决问题: 无阻塞。官方明确列出的 CLI BREAKING 只有 B-01；其余为需要实测确认的 bug-fix 行为变化或仅提示项。已核对本地 14.1.1 文档：CRLF 归一化后与 tag 快照完全一致。
- 需要下游注意的点: S-01、S-02、S-03、S-04 的旧/新输出要以 C 的实测为准；I-05 的具体报错文本未实测，不得写进 FAQ 当作已观察事实；目标版本固定 14.1.1，说明为什么不要停在 14.0.0。
