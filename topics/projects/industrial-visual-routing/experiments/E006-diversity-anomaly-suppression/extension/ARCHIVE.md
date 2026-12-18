# E006 追加研究归档范围

[成果与路线图](README.md) · [100 项索引](INDEX.md) · [全部固定配置](STATIC.md) · [复验步骤](RUNBOOK.md) · [资源账](RESOURCES.md)

## 只用仓库可以核对什么

从仓库根目录运行下列命令。只读，使用 Python 3.10 及以上的标准库。

~~~bash
python3 -B topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/verify_archive.py
~~~

- 核对原计划 64 项，以及追加研究的 100 份结果、设计入口与表格。每个数据目录都有一张文件表，列明随仓文件及 gpu41 原件的相对路径、字节数、CSV 数据行数与 SHA-256 前缀。
- 用随仓表格逐字节复核[422 行对照](results/overview/fixed.csv)、[16 组比较](results/overview/panels.csv)、[共同对照](results/overview/references.csv)及[逐产品差值](results/overview/products_delta.csv)。422 行包含 415 个固定压缩配置、3 个其他参照和 4 个按图选择候选。
- 核对三库汇总、同分 AP、双向转移、配对重抽胜次和 GPU 账。P61 160510 对共同 30 项的最低胜次为 1,245 / 2,000，来自 MVTec AD。此频率基于已反复使用的测试集，不能解释成新批次成功概率。

## 两份清单分别对应什么

| 范围 | 内容与定位 |
|---|---|
| [主分支清单](archive.csv) | 覆盖本目录随仓文件，排除清单自身。`sha256` 对应主分支字节，`gpu41_sha256` 对应原件，归档时新增的文件此列为空。 |
| [原始清单](results/overview/manifest.csv)与[原始逐文件表](results/overview/inventory/files.csv) | 对应 gpu41 封存的 6,085 个文件，共 2,853,783,269 字节。前者登记 43 个收尾文件，后者登记 6,041 个文件，再加清单自身。原始清单 SHA-256 为 `12f93f7c9641536bb21946a4d5a2079a376ce04e198d206f69e85369990a42c6`。 |

从完整目录选入 **2,217 项**，包含 365 份说明、645 份 CSV、192 张正文用图、989 个 Python 文件、18 个 C++ 文件、3 个 shell 文件及 5 份 JSON。保留报告引用的失败、纠错与复核记录。实现、测试、所选表格、图和 JSON 与原件逐字节一致。158 份 Markdown 调整了链接或阅读说明，标有「gpu41」的链接指向原件目录索引。另增 102 份数据目录索引、运行登记、本说明、校验程序、Git 属性与主分支清单。

其余 **3,868 项**仅保留在 gpu41，包括 3,781 份大表、分片和辅助 CSV，18 张未被正文引用的图，以及部分收据、待执行方案和现场调度文件。P36、P38、P41、P64 仅有准备工作，见[未启动项目](INDEX.md)。历史配置 `current.json` 只用于还原执行条件。最后启动边界和取消记录以[收尾记录](RESOURCES.md)为准。

## 如何定位原件

工作树位于 gpu41 的 `~/VTC-Research-routing-E006/`，创建时锁定计划 `1abc5c96142d351597480445ed64cf8f4562d4c9`，原 64 项归档为 `ed8f99f8358214016bcd9b6b6eb99c17db73150f`。原始清单的路径从 `topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/` 起算。逐图预测、特征、重抽明细、原始日志和证据包位于该工作树的 `.tmp/e006/`，模型与共享资产另见[原执行清单](../results/execution.json)。

[运行登记](results/run_index.csv)按运行 ID 排除[原计划登记](../results/run_index.csv)已有项。690 个追加运行目录中，687 个有 `accepted.json`，3 个为 [P47 的首版索引](dual_scale/API.md)。后者在加强 FP64 检查后因文件散列变化未获验收，`replaced_by` 指向从签收扫描重建的同库索引。`parents` 用 `|` 分隔，`dataset` 仅在配置或回执明确声明时填写。`artifact_root` 相对工作树根目录。记录数包含准备、计算与审核步骤，不能用来推算 GPU 小时。

在包含原始工作树的机器上，可按[复验步骤](RUNBOOK.md)加 `--full`，再核对 6,085 个原件、690 份配置、687 份验收记录和三个替换关系。完整逐图重建及约 702 GB 证据包复验须在原机执行。清单检验文件完整性，不替代独立复测。
