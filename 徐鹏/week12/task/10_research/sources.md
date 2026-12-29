# 来源索引（ripgrep 13.0.0 → 14.1.1）

访问日期：2026-12-29（Asia/Shanghai）。主证据是官方仓库带 tag 的
`CHANGELOG.md`。为避免上游 `master` 后续修改导致行号漂移，已把两份原文存为
研究快照；行号均指本地 `snapshots/CHANGELOG-14.1.1.md`。

## 快照与校验

| 快照 | 官方地址 | SHA-256 |
|---|---|---|
| `snapshots/CHANGELOG-14.1.1.md` | <https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md> | `d60f8cf2583aa295378437ca8856246991107a2c24aec62e329ef6a016bb84f4` |
| `snapshots/CHANGELOG-13.0.0.md` | <https://github.com/BurntSushi/ripgrep/blob/13.0.0/CHANGELOG.md> | `9197695885ce75214cb1384915a9cdff274aea0336032a42bcfcf2d09db24efe` |

快照获取方式：GitHub REST API `/repos/BurntSushi/ripgrep/contents/CHANGELOG.md?ref=<tag>`
（base64 解码后原样落盘）。两份内容均为对应 tag 的官方文件，未改写。

## 官方 release

| 版本 | 页面 | 关键信息 |
|---|---|---|
| 13.0.0 | <https://github.com/BurntSushi/ripgrep/releases/tag/13.0.0> | 发布日期 2021-06-12；基线版本 |
| 14.0.0 | <https://github.com/BurntSushi/ripgrep/releases/tag/14.0.0> | 发布日期 2023-11-26；唯一的 BREAKING CHANGES 小节 |
| 14.1.1 | <https://github.com/BurntSushi/ripgrep/releases/tag/14.1.1> | 发布日期 2024-09-08；目标版本 |

Windows x86_64 MSVC 资产（验证用，非本指南引用事实的唯一来源）：

- 13.0.0：<https://github.com/BurntSushi/ripgrep/releases/download/13.0.0/ripgrep-13.0.0-x86_64-pc-windows-msvc.zip>
  （1,734,357 字节；本次下载 SHA-256 `a47ace6f654c5ffa236792fc3ee3fefd9c7e88e026928b44da801acb72124aa8`）
- 14.1.1：<https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/ripgrep-14.1.1-x86_64-pc-windows-msvc.zip>
  （2,058,893 字节；本机 Scoop 缓存副本 SHA-256
  `d0f534024c42afd6cb4d38907c25cd2b249b79bbe6cc1dbee8e3e37c2b6e25a1`）

## 逐条变更 → 出处

| ID | 官方案例/Issue/PR | CHANGELOG 行锚点 |
|---|---|---|
| B-01 | <https://github.com/BurntSushi/ripgrep/issues/2288> | <https://github.com/BurntSushi/ripgrep/blob/14.1.1/CHANGELOG.md#L112-L116>、`#L199-L200` |
| S-01 | <https://github.com/BurntSushi/ripgrep/issues/2381> | `#L209-L210` |
| S-02 | <https://github.com/BurntSushi/ripgrep/issues/2198> | `#L195-L196` |
| S-03 | <https://github.com/BurntSushi/ripgrep/pull/2458> | `#L215-L216` |
| S-04 | <https://github.com/BurntSushi/ripgrep/issues/1376> | `#L103-L108`、`#L175-L176` |
| S-05 | 参数解析库变化无单独 issue；相关修复见列 | `#L103-L108`、`#L171-L172`、`#L179-L180`、`#L181-L182`、`#L203-L204` |
| S-06 | <https://github.com/BurntSushi/ripgrep/issues/2645> | `#L166-L167` |
| S-07 | <https://github.com/BurntSushi/ripgrep/issues/2884>、<https://github.com/BurntSushi/ripgrep/issues/2748> | `#L95-L101`、`#L12-L16`、`#L19-L20` |
| I-01 | <https://github.com/BurntSushi/ripgrep/issues/2643> | `#L164-L165` |
| I-02 | <https://github.com/BurntSushi/ripgrep/pull/2425> | `#L160-L161`、`#L118-L125` |
| I-03 | <https://github.com/BurntSushi/ripgrep/issues/665> | `#L142-L143` |
| I-04 | <https://github.com/BurntSushi/ripgrep/issues/1790> | `#L148-L149` |
| I-05 | <https://github.com/BurntSushi/ripgrep/issues/1838> | `#L152-L153` |
| I-06 | <https://github.com/BurntSushi/ripgrep/issues/1814>、<https://github.com/BurntSushi/ripgrep/issues/2524> | `#L150-L151`、`#L162-L163` |
| I-07 | 文件类型新增无单条 issue | `#L140-L141` |
| I-08 | <https://github.com/BurntSushi/ripgrep/issues/884>、<https://github.com/BurntSushi/ripgrep/issues/1648>、<https://github.com/BurntSushi/ripgrep/issues/1701>、<https://github.com/BurntSushi/ripgrep/issues/2243>、<https://github.com/BurntSushi/ripgrep/issues/2236>、<https://github.com/BurntSushi/ripgrep/issues/1891>、<https://github.com/BurntSushi/ripgrep/issues/2574>、<https://github.com/BurntSushi/ripgrep/issues/2623>、<https://github.com/BurntSushi/ripgrep/issues/1757>、<https://github.com/BurntSushi/ripgrep/issues/2523> | `#L171-L172`、`#L179-L184`、`#L185-L186`、`#L201-L204`、`#L225-L230` |
| I-09 | 性能项见下 | `#L127-L136` |
| 14.0.1 | <https://github.com/BurntSushi/ripgrep/issues/2653> | `#L71-L78` |
| 14.0.2 | <https://github.com/BurntSushi/ripgrep/issues/2658>、<https://github.com/BurntSushi/ripgrep/issues/2659>、<https://github.com/BurntSushi/ripgrep/issues/2662>、<https://github.com/BurntSushi/ripgrep/issues/2654> | `#L55-L68` |
| 14.0.3 | <https://github.com/BurntSushi/ripgrep/issues/2664> | `#L45-L52` |
| 14.1.0 | <https://github.com/BurntSushi/ripgrep/issues/2690>、<https://github.com/BurntSushi/ripgrep/issues/2684>、<https://github.com/BurntSushi/ripgrep/pull/2702> | `#L23-L42` |
| 14.1.1（正确性） | <https://github.com/BurntSushi/ripgrep/issues/2884> | `#L1-L16` |
| 14.1.1（构建 feature） | <https://github.com/BurntSushi/ripgrep/issues/2748> | `#L17-L20` |

## 性能项链接（I-09）

- <https://github.com/BurntSushi/ripgrep/issues/1746>
- <https://github.com/BurntSushi/ripgrep/issues/1760>
- <https://github.com/BurntSushi/ripgrep/pull/2591>
- <https://github.com/BurntSushi/ripgrep/pull/2642>

## 非文档证据（由 C 产出，见 30_verify）

命令行为差异以 30_verify 的 `run.log`、`baseline-v13.log` 和两个官方二进制的
实际输出为准；它们不是本次调研的来源，而是验证员对上述官方声明的实测证据。
本地 Scoop 安装的 14.1.1 `doc/CHANGELOG.md` 是 CRLF 行尾（84,213 字节），把
CRLF 归一化为 LF 后与 tag 快照逐字节一致（同为 82,502 字节、SHA-256
`d60f8cf...84f4`）。13.0.0/14.1.1 二进制文件 SHA-256 见
`30_verify/tools/SHA256SUMS.txt`。
