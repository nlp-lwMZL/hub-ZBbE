# 任务说明：给开源 CLI 写一份“可执行”的迁移指南

## 选题（主 Agent 已定死）

- 工具：**ripgrep**（`rg`），Rust 编写的开源递归搜索 CLI
- 上游仓库：<https://github.com/BurntSushi/ripgrep>
- 版本对：**v_old = 13.0.0（2021-06-12） → v_new = 14.1.1（2024-09-08）**
- 为什么选 14.1.1 而不是 14.0.0：14.0.0 之后的补丁声明修复了若干回归与正确性
  问题；迁移指南应把用户送到当前仍属 14.x 的最新补丁。具体事实由调研员从
  CHANGELOG 核实，不得凭印象写。
- 语言：简体中文；命令与输出保持原样
- 读者：在脚本、CI、编辑器集成或日常终端里调用 `rg` 的工程师

## 要交付什么

一份能照着做、也能自动验的迁移指南：

1. 一句话摘要 + 适用版本
2. 变更点清单（分「必改 / 建议改 / 仅提示」，每条带官方出处链接）
3. 至少 **5 组** before/after 命令对照；before 在 13.0.0 上可跑，after 在
   14.1.1 上可跑，并写明预期输出/差异
4. 可复制的迁移步骤
5. 一个可运行的迁移后自检脚本 `verify.sh`，以及真实运行日志 `run.log`
6. 一份踩坑 FAQ（只答有来源或有实测证据的问题）

## 硬约束

- 只使用 `10_research/changes.md` 与 `sources.md` 给出的已证实项，不编造变更。
- 命令环境：主平台为 Windows 10/11 的 **Git Bash**；脚本用 `bash`，其余命令按
  POSIX shell 书写（macOS/Linux/WSL 同样适用）。每条命令用到的测试文件必须
  由指南附录的 `demo-init.sh` 一次性生成。
- 不依赖用户机器的 `~/.ripgreprc` 或颜色/终端差异：命令里显式写
  `--no-config --color never`，多文件搜索用 `--sort path` 固定顺序。
- 验证必须用官方二进制：13.0.0 与 14.1.1 的 Windows x86_64 MSVC 发布包。
  主 Agent 已把工具放在 `task/30_verify/tools/`，C 只读使用。
- 验证脚本不接受“看起来对”：要有退出码判定，14.1.1 应全过，13.0.0 应失败。
- 不得静默改写上游文件；审查只出意见，主编只汇总与修订。

## 目录契约

先读 `task/CONTRACT.md`。写入边界、固定文件名、`DONE.md` 格式均以它为准。

## 主 Agent 预置的环境事实

- `task/30_verify/tools/ripgrep-13.0.0/extracted/ripgrep-13.0.0-x86_64-pc-windows-msvc/rg.exe`
- `task/30_verify/tools/ripgrep-14.1.1/rg.exe`
- 上述 14.1.1 的 `rg.exe` 与官方 Windows MSVC 发布包内二进制 SHA-256 一致
  （`f162b54d...c5d2`，完整值由 C 在 `tools/SHA256SUMS.txt` 记录）。
- 网络下载在部分环境会被拦截；验证只用已落盘的本地二进制，不需要联网。

## 主 Agent 验收勾选

见 `task/CONTRACT.md` 第 5 节；主 Agent 在 `50_final/README.md` 中逐项给出证据。
