---
experiment_id: E005
topic_id: industrial-visual-routing
title: DivPrune 的局部异常覆盖与微小缺陷召回
stage: 三库质量和配对复核完成
finding: VisA 动态抑制相对同权静态加权少检 25 张微小缺陷，少误报 5 张，未通过主裁决
next_step: 新批次复验静态正常先验，区分局部连续覆盖与判分限制
---

# DivPrune 的局部异常覆盖与微小缺陷召回

**[先读 REPORT.md](REPORT.md)**　同权静态加权检出 VisA 微小缺陷 275/722，动态抑制 250/722，配对召回差 −3.46 个百分点，95% 区间 [−5.96, −0.14]。动态抑制减少了相邻格选择，降低了目标面积保留率。当前方案不扩大。

反光或划伤连续占据多格时，降低邻近重复格的优先级，能否让微小缺陷更早入选、让模型少漏检？先在 KSDD2 开发集定权重，再以 VisA 微小缺陷检出为主，MVTec AD 和 KSDD2 检查迁移。每张图的视觉编码保留原分辨率，送入语言模型的视觉序列从 576 行缩至 192 行。

- [实验计划与公式](PLAN.md) · [服务器交接与授权模板](RUNBOOK.md) · [环境与 SDPA 接入](INTEGRATION.md)
- [选点器](selector.py) · [划分与调参规则](protocol.py) · [单卡分片](worker.py) · [校准与核算](evaluate.py) · [静态与实机复核](REVIEW.md)
- [上轮工业质量](../E003-industrial-quality/REPORT.md) · [后端差异](../E004-deployment-cost/BACKEND.md) · [项目状态](../../STATUS.md)

2026-12-15 · Tier 3 · gpu41 一轮。文献范围延续 [PLAN](PLAN.md) 的 partial，未作新颖性评审。代码路径为 `core-path-verified`，资源 `ready`，执行里程碑 `bounded-repro-verified`，本轮最近运行 `passed`。工程验收已完成，研究假设未通过。计划、交接与接入文件保留运行前版本。

## 从报告回到一次前向

本轮用 GitHub main 的 `d5ed14bb53c6c240659e3717cb019a2e2bb9840c`，实验目录 tree 为 `36532d1c8067fe9446ebf5ace4246bd173d501f1`。gpu41 上的实际工作树为 `~/VTC-Research-routing-E005`，路径中的 E005 使用大写 E。原始输入与上轮 SDPA 归档留在旧树 `~/VTC-Research-routing/.tmp/ivr`，只读复用。工作树中的 `.tmp/e005` 保存本轮私有证据，不能作为可随意删除的缓存。

1. [执行配置](results/execution.json)包含版本、输入、核验时间与预算。在[研究配置与裁决](results/study.json)按数据集找到校准、测试与区间 Run。按 [Run 文件](results/runs/)中的 `artifact_uri` 找到对应目录。[全部逻辑运行](results/runs.jsonl)由单条记录生成。每个目录的 `resolved.json` 包含实际命令和参数，`artifacts.json` 列出文件字节数与 SHA-256。每个分片的 `command`、`worker.log`、`uuid`、`start`、`end` 分别定位命令、进度与硬件。校准和测试还留有每片的 `launch.cmd`。
2. 用 `shards/NNN.jsonl.gz.done.json` 核对压缩文件、参考图清单、特征指纹及代码。整阶段的 `result.json` 对应开发冻结、正常阈值或测试主评分。[案例](results/cases.csv)中的 `case_key` 为图像 ID 的 SHA-256 前 16 位。私有汇总目录的 `case-index.json` 保存反查 ID 与分片的映射。用 `(dataset, split, id, arm)` 配对，在每个产品内用未舍入的分数和阈值重建报警。
3. [历史回归](results/regression.csv)中 `historical_run` 和 `score_run` 均指向上一轮。每个校准和测试阶段的 `regression.json` 保存前八个样本的配对定位、旧分片清单与差异。新记录中的旧父 Run 只承担核对作用，当前预测完全由 E005 生成。

### 在 gpu41 从原件复验

下列命令在本轮私有路径上运行，不启动 GPU。默认核对每份运行记录、所有登记的原始产物和快照，`--rebuild` 另外核对 E004 原始分片与评分文件哈希，从已验收的原始行、评分与区间重建主表，重新读掩码并重算各产品和补充对照的配对区间，逐字节对比。执行清单、资源账与图件按发布哈希查验。环境变量从当前工作树设置。

```bash
cd "$HOME/VTC-Research-routing-E005"
source .tmp/e005/env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY" -B -m unittest discover -s "$E5" -p 'test_*.py'
"$PY" -B "$E5/verify_evidence.py" --rebuild
"$TP" -B tools/build_index.py --check
"$TP" -B tools/validate_repository.py
```

### 表格与统计口径

CSV 中率和 AUROC 用 0–1 比例，表内差值为左减右。空白表示不适用或分母为零。报告将比例转为百分数，差值转为百分点。

| 需要核对的结论 | 轻量来源 |
|---|---|
| 选参、输入角色和类别参考库 | [开发冻结](results/freeze.json) · [开发曲线](results/dev.csv) · [角色隔离](results/roles.csv) · [正常库哈希与重合度](results/banks.csv) · [正常图分位数](results/normal_scale.csv) |
| 阈值、报警与配对差 | [逐类阈值](results/calibration.csv) · [主表](results/quality.csv) · [逐类原数](results/products.csv) · [配对区间](results/intervals.csv) · [分产品与补充区间](results/paired_checks.csv) · [逐产品移除](results/omit_product.csv) |
| 何时救回或丢失 | [报警转移与分解](results/transitions.csv) · [面积变化分组](results/area_changes.csv) · [共同覆盖与漏检](results/retention_pairs.csv) · [逐类案例](results/cases.csv) · [自然应答](results/readout.csv) · [近阈值检查](results/threshold_proximity.csv) |
| 是否选到证据 | [定位](results/localization.csv) · [前缀和终点覆盖](results/coverage.csv) · [连通分量](results/components.csv) · [轨迹差异](results/order.csv) · [首次分歧的选格](results/first_change.csv) |
| 原件与资源 | [分阶段费用](results/resources.csv) · [总资源](results/resources.json) · [回归](results/regression.csv) · [验收](results/acceptance.json) · [登记指标](results/metrics.csv) |

`transitions.csv` 的 `left_only` 是仅左侧报警的图数。异常图中代表救回，正常图中代表新增误报。`both` 和 `neither` 分别表示都报警和都不报警。分数项和阈值项按 [E003 分析约定](../E003-industrial-quality/ANALYSIS.md)取两种替换次序的平均，只对共用 Yes/No 对数分差的臂计算。`A_max` 和语言模型分数的尺度不同。分解值相加精确等于净报警变化，半次表示两条路径的平均。

`coverage.csv` 的 `any_hit`、`all_cells`、`full_but_missed` 是图数。`area` 是掩码面积保留率的逐图均值。`earlier_neighbor_share` 是按贪心顺序已存在相邻已选格的选点比例，八邻接，首格计入分母。`order.csv` 给出各段内第一次顺序变化的图数，分母包括未发生变化的图。前缀是同一条轨迹的截取。只有 192 格或完整参照的 576 格实际进入语言模型。

`retention_pairs.csv` 按两臂各自未命中、部分、全部相交格入选形成九格交叉表，`left_only` 指仅 DY 报警，`right_only` 指仅 ST 报警。`neither_but_D` 与 `neither_but_Amax` 可重叠。`missed_all_llm` 统计 D 与五个压缩臂全漏的图数，`only_Amax` 是其中由纯视觉分数报警的图数。

`first_change.csv` 只看同权两条轨迹的首个不同选择。`target_ST_only` 表示该步 ST 选到相交格而 DY 没有，DY 方向反之。`displaced_target_returns` 的候选分母还包括该步两者各自选了不同目标格的图。该项检查在 VisA 测试分片运行期间、汇总前加入，用于核查邻域机制。独立复核后增加的 `threshold_proximity.csv` 只统计 7B 判分与冻结报警线的距离。恰等于阈值与严格位于上下 10⁻⁶ 范围内的非同分分开计数，未更改报警。此前附加统计的说明和时间见[执行配置](results/execution.json)。这些检查都不改动 [PLAN 的裁决条件](PLAN.md)。

汇总运行 ID 为 `20261214T173747Z-gpu41-7dd71657d2b647f3b17ce7421affd68f`。其私有目录中，`sources.json` 锁定代码和表图，`independent_points.py` 与 `independent_intervals.py` 保存额外算术复验，`check_cases.py` 回查所有案例键。

私有证据须保留在 gpu41。哈希可核对文件一致性，当前只有同机归档，未做异地备份。既有 RUNBOOK 和 INTEGRATION 中的命令是执行前草案，实际命令、目录大小写和失败尝试以本轮记录为准。已有 Run 目录不应直接重新启动。恢复时应在新尝试目录中保存日志，并核对选定分片与原冻结完全一致。
