# log-summary：日志摘要自用技能

这是一个放在当前工作目录里的 DeepSeek Harness 自用技能示例。它把日志阅读变成一套固定流程：先用无依赖脚本做只读分诊，再回读原始行，最后输出带行号证据的摘要。

## 文件

| 文件 | 用途 |
|---|---|
| `SKILL.md` | 技能入口与指令。Harness 只常驻加载它的名称和描述，命中日志摘要任务时才读取正文。 |
| `scripts/triage.py` | 可选的确定性辅助脚本：统计级别、时间范围和归一化异常签名，只读、仅用 Python 标准库。 |
| `examples/app.log` | 31 行示例日志（含两行无级别堆栈）。 |
| `examples/app-summary.md` | 按本技能流程和示例日志生成的摘要。 |

## 存放位置与加载说明

技能只保存在当前工作目录：

```text
D:\workspace\nlp_study\徐鹏\week11\.dsh\skills\log-summary\
```

DSH 的项目技能发现会向上查找最近的含 `.git` 的祖先目录；当前 `week11` 位于父级 Git 仓库中，因此默认项目根是 `D:\workspace\nlp_study`，仅放在本工作目录的技能不会被默认扫描到。

为了让 Harness 能从当前工作目录加载、同时不把技能复制到别处，已在 DSH 的用户级技能根中建立目录联接：

```text
C:\Users\1\.dsh\skills\log-summary
    └─ 指向 → D:\workspace\nlp_study\徐鹏\week11\.dsh\skills\log-summary
```

入口只是链接，技能的 `SKILL.md`、脚本和示例文件仍然只保存在本工作目录。DSH 把该入口作为用户级技能 `log-summary` 发现；本会话的技能目录已实时出现它，并成功通过 `skill` 工具加载和运行了示例分诊。之后在本工作目录的新会话也可以直接说“总结这份日志”，或明确点名使用 `log-summary`。

不要再把技能文件复制到父级项目根或修改 DSH profile 配置。移动或重命名本工作目录会让入口失效，需要重新建立链接；删除入口可执行 `Remove-Item -LiteralPath 'C:\Users\1\.dsh\skills\log-summary'`（只删除链接，不删除目标文件）。

## 手动运行辅助脚本

在技能目录下：

```powershell
python scripts/triage.py examples/app.log --top 8 --samples 2
```

脚本只打印分诊结果，不写文件。`python` 不可用时可用 `py -3`，不支持 Python 时直接按 `SKILL.md` 人工阅读即可。日志不是 UTF-8 时脚本会以替换字符显示，需留意乱码并改用合适工具读取。

## 按需修改

- 想适配团队日志格式：调整 `SKILL.md` 的流程或扩展 `triage.py` 的级别/字段识别。
- 想让摘要更偏管理者汇报：把输出结构压缩为「结论、影响、时间线、待办」。
- 想做成多文件技能：保持 `SKILL.md` 精简，把长模板或示例放到同目录资源中，再从正文引用。
