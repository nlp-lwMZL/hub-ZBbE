# 行业速调 Skill：制作与 Harness 加载

## 1. Skill 说明

- 名称：`industry-scan`
- 目的：对任意指定行业做快速调研，输出带来源的中文简报。
- 触发条件：用户说“调研一下广告行业”“科技行业最新趋势”“帮我 scan 一个行业”时。
- 设计要点：不绑定具体行业，通过“信息源分层 + 交叉验证 + 来源清单”保证可复用性和可追溯性。

## 2. Skill 文件

路径：`week11/skills/industry-scan/SKILL.md`

## 3. Harness 加载方式

week11 使用自带的 `skills/registry.py` 扫描 `skills/*/SKILL.md`，无需额外配置：

- 常驻索引：`name`、`description`、`when_to_use` 拼入 system。
- 按需正文：会话开启 `skills_body` 后，问题命中 `triggers` 里的词才注入正文。

验证：`python -m skills.test_registry`，或访问服务的 `GET /skills`。
