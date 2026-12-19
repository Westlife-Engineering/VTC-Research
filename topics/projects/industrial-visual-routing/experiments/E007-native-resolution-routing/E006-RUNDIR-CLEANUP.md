# E006 运行目录清理记录

2026-12-19 01:29–01:30（UTC+8），gpu41。应用户要求，由 Claude Code 会话执行。机器可读的清单在 `~/VTC-Research-routing-E006/.tmp/e006/cleanup/20261218T172918Z-scan-cache-cleanup.json`。

**只删了 18 个封存 run 里的搜索缓存子目录，共 406.0 GB、216,346 个文件。** 成果目录、其余 708 个 run、banks、`$R/extension` 下各轮的码本与回放包、P25 校准包、`tmp/`、`expert/` 和清单类文件都没有动。运行目录从约 770 GB 降到 363 GB，`/home` 可用空间从 24,231 MiB 升到 440,454 MiB（local-measurement）。清理前的占用见 [RESOURCES.md](../E006-diversity-anomaly-suppression/extension/RESOURCES.md) §3。

| run 标签 | 删除的子目录 | 大小 GB | 文件数 |
|---|---|---:|---:|
| three-actions | `cells/` | 96.0 | 38,610 |
| risk-panorama | `signals/` | 65.7 | 19,796 |
| concentration-response | `cells/` | 59.4 | 26,208 |
| everywhere-bootstrap-MVTec | `groups/` | 36.5 | 4,800 |
| everywhere-bootstrap-VisA | `groups/` | 26.0 | 3,414 |
| risk-concentration-blend | `signals/` | 18.9 | 85,140 |
| mixture-bootstrap-VisA | `groups/` | 15.2 | 2,008 |
| mixture-bootstrap-KSDD2 | `groups/` | 14.1 | 924 |
| everywhere-bootstrap-KSDD2 | `groups/` | 13.9 | 912 |
| conditional-coverage-all-paired-VisA | `products/` | 13.4 | 18,704 |
| conditional-coverage-all-paired-MVTec | `products/` | 7.4 | 10,280 |
| exact-exchange-KSDD2 | `pieces/` | 7.5 | 1,655 |
| mixture-action-cube | `gates/` | 6.2 | 640 |
| switch-limits-P4、MS0740、MS0165、MS0924、mean4 | 各自的 `pieces/` | 每个 5.1 | 每个 651 |

这些子目录里是逐图逐设置的数组包、重抽分组和逐位置的报警计数。抽样看过：`groups/` 是形状 2048 × 2001 的重抽分组，`products/` 是 128 × 2001 × 2 的报警计数，`pieces/` 是逐位置的标志。

## 为什么这样删

用户选的是“只删搜索过程的中间量，结果与逐图记录完整保留”。

- **各 run 顶层的文件保留。** `config.json`、`accepted.json`、`inputs.json` 和顶层的小型数组都在，血缘追溯不受影响。这 18 个 run 的 `accepted.json` 里的哈希现在指向已删除的文件，状态记为 cleaned。
- **`$R/extension`（36 GB）整个保留。** 它起初被当成日志，核对代码后发现是各轮的码本、筛查与回放包：`operations/choice.py` 以 `R/'extension/peak_prefix'` 为根复核 P61。
- **`$R/tmp/`（1.9 GB）保留。** `rounds/` 下是按轮冻结的结果清单，另有被 RESOURCES.md 引用的 P64 选择器记录。
- **名字含 dev、replay、recheck 的 63 个 run 保留。** 它们属于正式轮次的开发集或复读记录，不是废弃的小试。
- **banks（23 GB）与 `residual-scale-cal-VisA`（8.4 GB）保留。** 前者是三库在 672² 下的正常库特征，后者的分片被 P61 的复核脚本读取。

## 删除后的核对

删除前后各运行一次只读校验，两次的输出逐字节一致（local-measurement）：

- `operations/check_overview.py --mode numbers`：退出码 0。
- `audit_public6.py`：退出码 0，核对 67 个文件、37 个 run 引用和 38.068504 GPU·小时。

## 影响

- 已发表的表和数字不受影响，汇总层校验照常运行。
- 上表 18 个 run 对应的穷举或重抽不能再从原始数组重做，相应结论以成果目录里的表为准。标签与轮次的对应没有逐一核对，按目录名看涉及 P27、P28、P29、P30、P33 等。
- P61 逐图复核所依赖的包仍在，但本次没有运行 `control.py run choice.py --verify`，因为 `control.py` 会写控制文件。依赖关系是按代码里的路径常量判断的。
