# ripgrep 13.0.0 → 14.1.1：迁移相关变更事实清单

> 调研员 A 产出。只陈述官方 changelog / release notes / issue 可证实的内容。
> 快照文件 `snapshots/CHANGELOG-14.1.1.md` 取自官方仓库 tag `14.1.1` 的
> `CHANGELOG.md`；`snapshots/CHANGELOG-13.0.0.md` 为旧版对照。行号均指
> `CHANGELOG-14.1.1.md`。全部链接见 `sources.md`。

## 范围

- 旧版：ripgrep **13.0.0**，发布于 2021-06-12。
- 新版：ripgrep **14.1.1**，发布于 2024-09-08；中间经过 14.0.0（2023-11-26）、
  14.0.1、14.0.2、14.0.3、14.1.0。
- 官方在 14.0.0 的 `**BREAKING CHANGES**` 下只列了 **1 条** CLI 行为破坏性变更
  （见 B-01）。其余要关注的是 bug fix 造成的可观察行为变化、输出/错误文本变化，
  以及为什么应直接落到 14.1.1 而不是 14.0.0。

## 一、必改（BREAKING CHANGES）

### B-01 `-C` 与 `-A` / `-B` 混用时的覆盖关系变了

- 官方原文：`rg -C1 -A2` used to be equivalent to `rg -A2`, but now it is
  equivalent to `rg -B1 -A2`。`-A` 和 `-B` 不再完全覆盖 `-C`，只部分覆盖。
- 旧行为（13.0.0）：`-C1 -A2` ≡ `-A2`；不显示匹配行之前的上下文。
- 新行为（14.1.1）：`-C1 -A2` ≡ `-B1 -A2`；保留 1 行前文、2 行后文。
- 迁移动作：审计所有把 `-C/--context` 与 `-A/--after-context` 或 `-B/--before-context`
  写在一起的调用。要「匹配行前 1 行 + 后 2 行」用 `-B1 -A2`；要「只保留后 2 行」
  用 `-A2`。不要依赖混写时的旧语义。
- 出处：CHANGELOG L112–L116、L199–L200；issue #2288；release 14.0.0。
- 分档理由：官方明确标注 BREAKING CHANGES，会改变脚本/报告中的输出行数。

## 二、建议改（官方 bug fix / 重写导致的可观察行为变化）

### S-01 `-p/--pretty` 与 `--no-line-number` 等 flag 的覆盖关系按「后者生效」统一

- 官方：Make `-p/--pretty` override flags like `--no-line-number`。
- 旧行为：`rg --no-line-number -p PATTERN FILE` 仍不显示行号（`-p` 被压住）。
- 新行为：上述写法显示行号；因为参数解析库更换后 flag 覆盖更一致，后出现的
  flag 生效。若仍想不要行号，把 `--no-line-number` 写在 `-p` 后面。
- 迁移动作：脚本里混用 `-p/--pretty` 与 `--no-line-number`、`--no-heading` 等
  覆盖型 flag 时，重排顺序或删掉冲突 flag，并重新确认 golden output。
- 出处：CHANGELOG L209–L210（BUG #2381）；参数解析库整体变化见 L103–L108。
- 注意：具体两种顺序的实测结果由验证报告给出；本条结论以实测为准。

### S-02 `--no-ignore-dot` 现在同时不读 `.rgignore`（以前只忽略了 `.ignore` 一侧）

- 官方：Fix bug where `--no-ignore-dot` would not ignore `.rgignore`。
- 旧行为：`--no-ignore-dot` 下 `.ignore` 被忽略，但 `.rgignore` 规则仍生效，
  被 `.rgignore` 排除的文件不会出现在结果中。
- 新行为：`.ignore` 与 `.rgignore` 的规则都不再读取；原本被 `.rgignore`
  排除的文件会重新出现在结果中。`.gitignore` 不受此 flag 影响。
- 迁移动作：脚本依赖「不搜索 `.rgignore` 条目」时改用 `--ignore-file .rgignore`
  显式保留，或升级后调整预期；不能继续假设 `--no-ignore-dot` 还会读 `.rgignore`。
- 出处：CHANGELOG L195–L196（BUG #2198）。

### S-03 `--trim` 先于 `-M/--max-columns` 生效

- 官方：Make `--trim` run before `-M/--max-columns` takes effect.
- 旧行为：先按未 trim 的列宽判断是否超过 `-M`，带大量前导空格的匹配行会先被判定
  为超长，输出 `[Omitted long matching line]`。
- 新行为：先去掉行首空白，再判断列宽；同样的命令行现在可以正常输出匹配行。
- 迁移动作：检查用 `--trim` + `-M` 控制日志/摘要长度的脚本，旧输出可能被误判为
  “无匹配内容”；升级后输出变多，需要重新确认下游截断逻辑。
- 出处：CHANGELOG L215–L216（BUG #2458，PR）。
- 注意：`--trim` 的官方手册只承诺去掉每行**开头**的 ASCII 空白（14.1.1 手册原文：
  “all ASCII whitespace at the beginning of each line printed will be removed”），
  不要写成“去掉首尾空白”。

### S-04 `--no-ignore --ignore-vcs` 的覆盖顺序按「后者仅恢复 VCS 规则」生效

- 官方：参数解析库更换后 flag overrides 更一致；例：`--no-ignore --ignore-vcs`
  disables all filtering related to ignore rules except for rules found in VCS
  such as git。对应 Bug #1376：Using `--no-ignore --ignore-vcs` now works as one
  would expect。
- 旧行为（13.0.0）：`--no-ignore` 之后再加 `--ignore-vcs` 实际不恢复 `.gitignore`；
  所有被忽略的文件都会出现。顺序反过来同样全出现。
- 新行为：`--no-ignore --ignore-vcs` 重新尊重 `.gitignore`（被 gitignore 的文件
  不出现），但 `.ignore` / `.rgignore` 的规则不再生效。
- 迁移动作：想「只关闭非 VCS 的忽略、保留 `.gitignore`」→ 用新顺序
  `--no-ignore --ignore-vcs`；想「全部忽略规则都不生效」→ 只用 `--no-ignore`，
  或把 `--no-ignore` 放在 `--ignore-vcs` 之后（新解析器后者生效）。
- 出处：CHANGELOG L103–L108、L175–L176（BUG #1376）。

### S-05 参数解析库更换，错误信息与部分重复 flag 行为变化

- 官方：switched the library it uses for argument parsing；error messages have
  changed somewhat；flag overrides more consistent。
- 旧行为：错误形如 `error: Found argument '-d' which wasn't expected...` 并附
  `USAGE:` 长文本；无法识别的 flag 报错文本见 13.0.0 实测。
- 新行为：错误形如 `rg: unrecognized flag ...`；覆盖语义更一致（S-01、S-04）。
  同次发布还修复了多处 flag 解析问题，例如重复 `-v/--invert-match` 不再报错
  （BUG #884）、`--sort` 对 `path` 以外的值（BUG #2243）、带值的短 flag 偶尔失败
  （BUG #1648）、部分 flag 不能重复（BUG #1701）。
- 迁移动作：不要用 stderr 全文匹配判断错误类型；用退出码（0 有匹配、1 无匹配、
  2 出错）或 `--json`。CI 若有 golden stderr 需更新。
- 出处：CHANGELOG L103–L108；BUG #884 L171–L172、#1648 L179–L180、#1701
  L181–L182、#2243 L203–L204。

### S-06 `--version` 输出格式扩展（包含 PCRE2 可用性）

- 官方：The `--version` output will now also contain PCRE2 availability
  information。
- 旧行为：首行 `ripgrep 13.0.0 (rev ...)`，随后是 SIMD compiled/runtime 两行。
- 新行为：首行版本可读，但后面多了空行、`features:+pcre2`、`simd(compile):...`、
  `simd(runtime):...` 和 PCRE2 版本行。
- 迁移动作：版本探测只取首行的版本字段（见终稿 FAQ），不要依赖固定行数、
  行号或 “SIMD” 行存在与否。
- 出处：CHANGELOG L166–L167（FEATURE #2645）。

### S-07 默认 regex 引擎重写；应直接升级到 14.1.1 并回归关键正则

- 官方：14.0.0 contains a rewrite of its regex engine；“You generally shouldn't
  notice any changes, except for some searches may get faster”；同时官方把
  `--generate`、超链接、参数解析替换列为 14.0.0 的头条变化。
- 证据表明 14.0.0 的匹配语义并非完全等价：14.1.1 明确说明修复了
  `grep-regex` 内层字面量优化导致的漏报（false negatives）bug #2884，
  示例正则为 `(?i:e.x|ex)` 应匹配 `e-x`。14.1.1 还移除了经常失效的
  `simd-accel` Cargo feature（#2748）。
- 迁移动作：目标直接 pin **14.1.1**，不要停在 14.0.0；对含交替、内层字面量、
  大小写不敏感的复杂正则跑一遍已有回归用例再全量切换。官方没有把 regex 重写
  列为 breaking change，但对正确性敏感的场景应视为行为风险。
- 出处：CHANGELOG L95–L101、L12–L16、L19–L20。

## 三、仅提示（新增能力 / 文档 / 构建 / 已修复的边角问题）

- **I-01 `-d` 成为 `--max-depth` 的短选项**（#2643，L164–L165）。10 秒探查：
  13.0.0 不识别 `-d`，14.1.1 可用；属于新简写，不必修改旧脚本，新脚本可用。
- **I-02 `--generate man|complete-bash|...` 可在运行时生成手册/补全**（#2425，
  L160–L161；构建流程变化 L118–L125）。以前手册/补全随 release 包分发或构建时
  用 asciidoc 生成；打包脚本可改用 `rg --generate`，普通用户不强制迁移。
- **I-03 新增 `--hyperlink-format`（opt-in）**（#665，L142–L143）。默认不输出
  超链接，不会破坏现有管道。
- **I-04 新增 `--stop-on-nonmatch`**（#1790，L148–L149）。
- **I-05 开启二进制检测时搜索 NUL 字节现在会报错**（#1838，L152–L153）。
  若脚本故意搜索 NUL，需显式处理该错误；本次未实测，写入 FAQ 时不得编造具体文本。
- **I-06 `--help` 输出对 flag 分组；`--debug` 会说明搜索的是 stdin 还是 `./`**
  （#1814，L150–L151；#2524，L162–L163）。`--help` 的文本布局不应被脚本精确匹配。
- **I-07 文件类型表增加/改进了 Ada、DITA、Elixir、Fuchsia、Gentoo、Gradle、
  GraphQL、Markdown、Prolog、Raku、TypeScript、USD、V**（L140–L141）。
  使用 `-t` 的结果集合可能因新增 glob 而变化。
- **I-08 其他行为修复（按需阅读 issue）**：`-w/--word-regexp` 多个修复（#1891
  L185–L186、#2574 L227–L228、#2623 L229–L230）；gitignore 尾部 `\/`（#2236
  L201–L202）；`--no-ignore` 与 `.rgignore` 父目录/子目录搜索（#1757 L183–L184、
  #2198）；Windows 可执行文件搜索认 `.com`（#2523 L225–L226）；`--sort` 非 path
  值（#2243 L203–L204）。这些是 bug fix，不保证旧版与新版的边角行为一致。
- **I-09 性能优化**：内层字面量、`\b` 环视、并行遍历 work stealing 等
  （L127–L136）。不改变接口语义，仅提示。

## 四、补丁线：为什么目标版本是 14.1.1（不是 14.0.0）

| 版本 | 官方声明的关键修复/变化 | 快照行 |
|---|---|---|
| 14.0.1 | 修复 Windows 上 `cargo install ripgrep` 缺 `pkg/windows/Manifest.xml`（#2653） | L71–L78 |
| 14.0.2 | 修复 `--null-data --line-regexp` 的部分回归（#2658）；fish 补全（#2659）；`-i` 文档笔误（#2662）；deb 校验和（#2654） | L55–L68 |
| 14.0.3 | 修复 `--sortr=path`（原文：源码里遗留 `todo!()`；#2664） | L45–L52 |
| 14.1.0 | 修复 `ignore` crate 无界内存增长（链接 #2690）；fish 补全（#2684）；Lean/Meson 文件类型；新增 ARM 发布目标（#2702） | L23–L42 |
| 14.1.1 | 修复可能漏报匹配的 bug（#2884，示例 `(?i:e.x|ex)` 对 `e-x`）；移除 `simd-accel` feature（#2748） | L1–L20 |

结论：迁移目标应写 **14.1.1**。这些是官方 changelog 的版本声明；本清单没有把
14.0.0 的所有 inner-literal/性能优化展开成逐条命令。

## 五、未纳入（避免过度声称）

- 没有找到 13.0.0→14.1.1 官方声明的其他 `BREAKING CHANGES`；不要为了凑数把普通
  新增或 bug fix 说成 breaking。
- 没有证据支持「所有 regex 语义完全不变」；只能说官方目标是通常无感，且 14.1.1
  修了一个已知漏报。不要把第三方 issue 的个别回归写成官方声明。
- 未实测的条目（I-05 的具体错误文本、I-06 help 文本、I-07 类型集合）只作提示，
  不写成 before/after 的预期输出。
