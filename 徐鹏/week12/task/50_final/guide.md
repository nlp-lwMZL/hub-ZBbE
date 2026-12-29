# ripgrep 13.0.0 → 14.1.1 可执行迁移指南

## 1. 一句话摘要

把 `rg` 从 **13.0.0** 升到 **14.1.1** 时，唯一被官方明确标为破坏性变更的是
`-C` 与 `-A/-B` 的覆盖关系；其余风险来自一批 bug fix 带来的输出变化，因此升级
后要用回归用例和自检脚本重验，不要停在 14.0.0。

## 2. 适用版本与读者

- 迁移前：ripgrep **13.0.0**（2021-06-12）
- 迁移后：ripgrep **14.1.1**（2024-09-08），不要停在 14.0.0
- 读者：脚本、CI、编辑器集成、终端用户；尤其是把 `rg` 输出当成稳定文本的集成
- 命令环境：Windows 的 Git Bash（同样适用于 macOS/Linux/WSL 的 POSIX shell）
- 出处基准：<https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md>

## 3. 变更点清单

### 必改

| ID | 变更 | 为什么影响你 | 出处 |
|---|---|---|---|
| B-01 | `-C1 -A2` 过去等价于 `-A2`，现在等价于 `-B1 -A2`；`-A/-B` 只部分覆盖 `-C` | 混用这些 flag 的命令会多出/保留匹配行前文，输出行数变了 | [CHANGELOG L112–L116](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L112-L116)、[#2288](https://github.com/BurntSushi/ripgrep/issues/2288) |

### 建议改

| ID | 变更 | 迁移动作 | 出处 |
|---|---|---|---|
| S-01 | `-p/--pretty` 现在能覆盖 `--no-line-number` 等 flag；解析器改成「后出现者生效」 | 重排或删掉冲突 flag，重验输出 | [L209–L210](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L209-L210) / [#2381](https://github.com/BurntSushi/ripgrep/issues/2381) |
| S-02 | `--no-ignore-dot` 现在连 `.rgignore` 也不读；旧版仍会读 `.rgignore` | 依赖旧筛选结果的脚本要更新预期 | [L195–L196](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L195-L196) / [#2198](https://github.com/BurntSushi/ripgrep/issues/2198) |
| S-03 | `--trim` 先执行，然后才判断 `-M/--max-columns` | 旧版被省略的长行现在可能直接输出；重验下游截断 | [L215–L216](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L215-L216) / [PR #2458](https://github.com/BurntSushi/ripgrep/pull/2458) |
| S-04 | 参数覆盖更一致：`--no-ignore --ignore-vcs` 只恢复 VCS 忽略规则 | 想只保留 `.gitignore` 用新顺序；想全部忽略只用 `--no-ignore` 或把 `--no-ignore` 放后面 | [L103–L108](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L103-L108) / [#1376](https://github.com/BurntSushi/ripgrep/issues/1376) |
| S-05 | 参数解析库更换，错误信息变化；部分重复 flag/`--sort` 行为修复 | 不要匹配 stderr 全文；用退出码 0/1/2 或 `--json` | [L103–L105](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L103-L105)、[#884](https://github.com/BurntSushi/ripgrep/issues/884)、[#2243](https://github.com/BurntSushi/ripgrep/issues/2243) |
| S-06 | `--version` 增加 PCRE2 可用性、`features:`、`simd(...)` 等多种行 | 版本探测只取首行版本字段，别数固定行 | [L166–L167](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L166-L167) / [#2645](https://github.com/BurntSushi/ripgrep/issues/2645) |
| S-07 | 默认 regex 引擎重写；14.1.1 修复了可能漏报匹配的 bug（#2884） | 直接 pin 14.1.1，对复杂正则跑既有回归 | [L95–L101](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L95-L101)、[L12–L16](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L12-L16) |

### 仅提示（新增能力 / 不用改旧脚本）

- **I-01**：`-d` 是 `--max-depth` 的新短选项（[L164–L165](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L164-L165)、[#2643](https://github.com/BurntSushi/ripgrep/issues/2643)）。
- **I-02**：`rg --generate man` / `rg --generate complete-bash` 等在运行时生成手册与补全（[L160–L161](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L160-L161)、[PR #2425](https://github.com/BurntSushi/ripgrep/pull/2425)）。
- **I-03**：新增 opt-in 的 `--hyperlink-format`（[#665](https://github.com/BurntSushi/ripgrep/issues/665)）。
- **I-04**：新增 `--stop-on-nonmatch`（[#1790](https://github.com/BurntSushi/ripgrep/issues/1790)）。
- **I-05**：开启二进制检测时搜索 NUL 字节现在会报错（[#1838](https://github.com/BurntSushi/ripgrep/issues/1838)）。
- **I-06**：`--help` 的 flag 现在分组；`--debug` 会说明搜索的是 stdin 还是 `./`（[#1814](https://github.com/BurntSushi/ripgrep/issues/1814)、[#2524](https://github.com/BurntSushi/ripgrep/issues/2524)）。
- **I-07**：文件类型表新增/改进了 Ada、Elixir、Markdown、TypeScript 等，`-t` 的结果集合可能变化（[L140–L141](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L140-L141)）。
- **I-08**：14.1.0 修复了 `ignore` crate 的无界内存增长；14.1.1 移除了 `simd-accel` Cargo feature（[L23–L42](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L23-L42)、[#2748](https://github.com/BurntSushi/ripgrep/issues/2748)）。

### 为什么目标是 14.1.1，不是 14.0.0

14.0.1 修 Windows `cargo install` 缺 manifest；14.0.2 修 `--null-data
--line-regexp` 回归；14.0.3 修 `--sortr=path`（原文说源码里遗留 `todo!()`）；
14.1.0 修 `ignore` crate 无界内存增长；**14.1.1 修了可能漏报的匹配 bug #2884**
（示例正则 `(?i:e.x|ex)` 对 `e-x`）。这些都有官方 changelog 条目，详见
`10_research/changes.md` 第四节的表与行号。

## 4. before/after 命令对照

> 以下 before 命令在 **13.0.0** 上执行，after 命令在 **14.1.1** 上执行。
> 输出是本机 Windows Git Bash 实测结果；Windows 上路径分隔符是 `\`，Linux/macOS
> 会是 `/`。随包的 `verify.sh`（见第 6 节）会规范化路径后断言。

### 4.0 准备夹具

在空目录里执行随包脚本（正文附录有完整脚本；也可直接运行已提供的
`demo-init.sh`），然后进入夹具目录：

```bash
bash demo-init.sh
cd rg-migration-demo
```

### 4.1 停止把 `-C` 和 `-A/-B` 混着写（B-01，必改）

Before（13.0.0）——`-A2` 完全压过 `-C1`，没有 `line4` 这行前文：

```bash
rg --no-config --color never -C1 -A2 alpha context.txt
```

```text
line1 alpha A
line2
line3
--
line5 alpha B
line6
line7
```

After（14.1.1）——把期望语义写全：前 1 行、后 2 行：

```bash
rg --no-config --color never -B1 -A2 alpha context.txt
```

```text
line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7
```

如果你要保留的其实是旧版的「只看后面 2 行」，迁移后改用 `rg --no-config
--color never -A2 alpha context.txt`（`-C1 -A2` 原样保留会在 14.1.1 得到上面前
1 后 2 的结果）。

### 4.2 不要再依赖 `--no-line-number` 压住 `-p`（S-01）

Before（13.0.0）——没有行号：

```bash
rg --no-config --no-line-number -p --color never alpha pretty.txt
```

```text
alpha first
alpha second
```

After（14.1.1）——去掉多余的 `--no-line-number`：

```bash
rg --no-config -p --color never alpha pretty.txt
```

```text
1:alpha first
3:alpha second
```

确实想关行号，新版的顺序应是 `-p --color never --no-line-number`（把
`--no-line-number` 放在 `-p` 之后）。`--color never` 要放在 `-p` 后面，否则
`-p` 会让输出带颜色控制符。

### 4.3 用新的短选项 `-d` 代替 `--max-depth`（I-01，仅新增别名）

Before（13.0.0）：

```bash
rg --no-config --color never --max-depth 1 alpha depth
```

After（14.1.1）：

```bash
rg --no-config --color never -d 1 alpha depth
```

两者输出相同，只搜索直接子文件（嵌套的 `deep.txt` 不出现）：

```text
depth\top.txt:alpha top
```

这是 Windows 上的原样输出（`top.txt` 前是反斜杠）；macOS/Linux 显示为
`depth/top.txt:alpha top`。旧版不识别 `-d`，保留长选项同样可用。

### 4.4 `--no-ignore-dot` 不再读 `.rgignore`（S-02）

Before（13.0.0）——`.ignore` 被停用，但 `.rgignore` 仍在生效，
`ignored-by-rg.txt` 搜不到：

```bash
rg --no-config --color never --no-ignore-dot --sort path -l alpha dotdemo
```

```text
dotdemo\ignored-by-dot.txt
dotdemo\visible.txt
```

After（14.1.1）——两个 ignore-dot 文件都不生效，原本被 `.rgignore` 隐藏的
`ignored-by-rg.txt` 出现了：

```bash
rg --no-config --color never --no-ignore-dot --sort path -l alpha dotdemo
```

```text
dotdemo\ignored-by-dot.txt
dotdemo\ignored-by-rg.txt
dotdemo\visible.txt
```

> `.gitignore` 不受 `--no-ignore-dot` 影响。`-l` 输出的是匹配文件的路径，
> 文件本身的匹配内容是 `alpha hidden by rgignore` 等。

### 4.5 `--trim` + `-M`：先裁空白再判断长度（S-03）

Before（13.0.0）——未 trim 的行宽 15 > 10，被省略：

```bash
rg --no-config --color never --trim -M 10 alpha long.txt
```

```text
[Omitted long matching line]
```

After（14.1.1）——先 trim 得到 `alpha`（宽 5），正常输出：

```bash
rg --no-config --color never --trim -M 10 alpha long.txt
```

```text
alpha
```

### 4.6 `--no-ignore --ignore-vcs`：只重新启用 VCS 忽略规则（S-04）

Before（13.0.0）——`--ignore-vcs` 被 `--no-ignore` 压住，所有文件都出现：

```bash
rg --no-config --color never --no-ignore --ignore-vcs --sort path -l alpha gitdemo
```

```text
gitdemo\dotignored.txt
gitdemo\gitignored.txt
gitdemo\keep.txt
gitdemo\rgignored.txt
```

After（14.1.1）——`.gitignore` 重新生效（`gitignored.txt` 消失），
`.ignore`/`.rgignore` 仍停用：

```bash
rg --no-config --color never --no-ignore --ignore-vcs --sort path -l alpha gitdemo
```

```text
gitdemo\dotignored.txt
gitdemo\keep.txt
gitdemo\rgignored.txt
```

如果你要的是「所有忽略规则都不生效」，迁移后用 `rg --no-config --color never
--no-ignore --sort path -l alpha gitdemo`（不要在 `--no-ignore` 后面再写
`--ignore-vcs`）。

## 5. 迁移步骤

1. **记录并备份现状**：`rg --version`、现有命令/脚本、配置（尤其
   `RIPGREP_CONFIG_PATH`）以及关键搜索的 golden output。
2. **先装 14.1.1 的并行环境**：用官方 release 或包管理器固定到 14.1.1，不要
   把 14.0.0 当过渡目标。保留 13.0.0 二进制以便回滚和对比。
3. **改调用点**：全局搜索 `-C`/`--context` 与 `-A/-B` 混用的参数（B-01）；
   再检查 `-p` 与其他覆盖型 flag 的顺序（S-01）、`--no-ignore-dot`（S-02）、
   `--trim`+`-M`（S-03）、`--no-ignore`+`--ignore-vcs`（S-04）。
4. **改输出消费者**：stderr 文本、`--version` 行数、`--help` 布局、文件类型结果
   若被脚本解析，按 S-05/S-06/I-06/I-07 改为结构化/首行解析。
5. **回归**：先跑 `bash verify.sh`（见下节）确认本指南覆盖的迁移行为；再跑你自己
   的搜索 golden 用例，重点包含复杂正则（S-07）。
6. **全量切换**：CI、编辑器集成、个人 shell 别名一起切换；观察一段时间的匹配
   数量与输出行数。
7. **回滚**：重新安装 13.0.0 并恢复旧 PATH 即可；本次没有不可逆的数据格式迁移。

## 6. 一键自检

随包的 `verify.sh` 不联网、不改仓库：它用 `mktemp -d` 建自己的夹具并清理，
逐个跑本指南的 after 命令并比较输出。退出码 0 表示全过，1 表示有失败，2 表示
用法/环境错误。

```bash
# 用 PATH 中的 rg（应为 14.1.1）
bash verify.sh
# 或显式指定二进制
bash verify.sh /path/to/rg-14.1.1
# 可选：拿旧版跑 --before 模式，验证旧行为
bash verify.sh --before /path/to/rg-13.0.0
```

实测日志见 `30_verify/run.log`（14.1.1 全过）与 `30_verify/baseline-v13.log`
（13.0.0 跑 before 对照）。`verify.sh` 的完整内容随交付。

## 7. 踩坑 FAQ

### Q1 升级后同一个 `rg -C1 -A2` 多出了前一行？

预期变化。新版 `-C1 -A2` 等价于 `-B1 -A2`。要前 1 后 2 就写 `-B1 -A2`；要前 0
后 2 就写 `-A2`。出处：[CHANGELOG L112–L116](https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L112-L116)。

### Q2 为什么 `--no-line-number -p` 还是有行号？

新版 flag 覆盖更一致，后写的 `-p` 生效。删掉 `--no-line-number`，或把它移到
`-p` 之后。`--color never` 也放在 `-p` 后面才不会被 `-p` 覆盖。

### Q3 为什么 `--no-ignore-dot` 反而搜到了更多文件？

因为旧版漏掉了 `.rgignore`：13.0.0 的 `--no-ignore-dot` 已停用 `.ignore`，但
`.rgignore` 仍生效；新版修正后两者都不读。`.gitignore` 在两个版本里都不受
`--no-ignore-dot` 影响。升级后请更新筛选结果的预期，或者暂留 13.0.0。

### Q4 为什么 `--trim -M 10` 以前省略的行现在显示了？

新版先 trim 再判断最大列宽。下游若靠 `[Omitted long matching line]` 判定“无
匹配”，要改成用退出码判断，并重新设定期望输出。

### Q5 `--no-ignore --ignore-vcs` 为什么还受 `.gitignore` 限制？我想全量搜？

这正是新版修复后的预期：该组合只重新启用 VCS 忽略规则。需要所有忽略规则都
不生效时只用 `--no-ignore`（或把它写到 `--ignore-vcs` 后面）。

### Q6 我应该装 14.0.0 还是 14.1.1？

装 **14.1.1**。14.0.x 之后的补丁修了 `--sortr=path`、`--null-data --line-regexp`
回归、内存增长和可能漏报匹配的 bug #2884。不要从 13.0.0 跳到一个不带补丁的
14.0.0。

### Q7 我的脚本解析 `rg --version` 或错误文本挂了？

`--version` 后面新增了 PCRE2、features、simd 行；错误信息也换了解析库。版本只取
首行字段；错误判断用退出码（0 有匹配 / 1 无匹配 / 2 出错）或 `--json`，别匹配
stderr 全文。`--help` 同理。出处：S-05、S-06、I-06。

### Q8 `-d 1` 报错 / `--generate man` 不能用？

你在用 13.0.0。`-d` 与 `--generate` 是 14.x 的新能力；先用 `rg --version`
确认版本。旧脚本继续写 `--max-depth 1` 即可，不必为了升级强制换短选项。

### Q9 升级后某些正则匹配数变了，是幻觉吗？

14.0.0 重写了 regex 引擎。官方称通常无感，但 14.1.1 确实修复了内层字面量优化
造成的漏报（#2884）。先确认是 14.1.1，再把可疑正则与样本做成回归用例；在
拿到证据前不要把它归因成“引擎一定完全兼容”。

### Q10 验证脚本里为什么不用裸 `rg -p`？

`-p/--pretty` 会强制彩色输出（除非 `--color never` 放在它后面），所以指南命令
统一把 `--color never` 写在 `-p` 后面；其余命令把 `--no-config --color never`
放在前面，保证不读取你的配置、不夹带 ANSI 转义。实测中把 `--color never`
写在 `-p` 之前会重新带出颜色控制符，`verify.sh` 的 A2 断言要求 stdout 是无
ANSI 的纯文本。

## 附录 A：夹具脚本 `demo-init.sh` 原文

下面是与同目录 `demo-init.sh` 文件逐字一致的内容；在空目录执行 `bash demo-init.sh` 即生成第 4 节所用夹具。

```bash
#!/usr/bin/env bash
# 生成《ripgrep 13.0.0 -> 14.1.1 迁移指南》用的演示夹具。
# 用法：在希望放置夹具的目录执行  bash demo-init.sh [目标目录]
# 默认目标目录为 ./rg-migration-demo，必须尚不存在。
set -eu

target="${1:-rg-migration-demo}"
if [ -e "$target" ]; then
  echo "目标已存在：$target（请先删除或换一个目录）" >&2
  exit 1
fi

mkdir -p "$target/depth/nested" "$target/dotdemo" "$target/gitdemo/.git"

# 1) -C 与 -A/-B 混用：匹配在第 1、5 行。
cat > "$target/context.txt" <<'EOF'
line1 alpha A
line2
line3
line4
line5 alpha B
line6
line7
EOF

# 2) --pretty 与 --no-line-number：匹配在第 1、3 行。
cat > "$target/pretty.txt" <<'EOF'
alpha first
filler
alpha second
EOF

# 3) -d/--max-depth：只应搜索 depth 的直接子文件。
printf '%s\n' 'alpha top' > "$target/depth/top.txt"
printf '%s\n' 'alpha deep' > "$target/depth/nested/deep.txt"

# 4) --no-ignore-dot 与 .rgignore/.ignore。
printf '%s\n' 'ignored-by-rg.txt' > "$target/dotdemo/.rgignore"
printf '%s\n' 'ignored-by-dot.txt' > "$target/dotdemo/.ignore"
printf '%s\n' 'alpha hidden by rgignore' > "$target/dotdemo/ignored-by-rg.txt"
printf '%s\n' 'alpha hidden by dotignore' > "$target/dotdemo/ignored-by-dot.txt"
printf '%s\n' 'alpha visible' > "$target/dotdemo/visible.txt"

# 5) --trim 先于 -M：未 trim 的整行宽于 10，trim 后只有 5 个字符。
printf '%s\n' '          alpha' > "$target/long.txt"

# 6) --no-ignore --ignore-vcs：.gitignore 应保留，.ignore/.rgignore 应失效。
#    只创建 .git 目录即可让 ignore crate 识别为 VCS 仓库，不依赖 git 命令。
printf '%s\n' 'gitignored.txt' > "$target/gitdemo/.gitignore"
printf '%s\n' 'dotignored.txt' > "$target/gitdemo/.ignore"
printf '%s\n' 'rgignored.txt' > "$target/gitdemo/.rgignore"
printf '%s\n' 'alpha gitignored' > "$target/gitdemo/gitignored.txt"
printf '%s\n' 'alpha dotignored' > "$target/gitdemo/dotignored.txt"
printf '%s\n' 'alpha rgignored' > "$target/gitdemo/rgignored.txt"
printf '%s\n' 'alpha keep' > "$target/gitdemo/keep.txt"

echo "夹具已生成：$target"
```
