---
experiment_id: E010
topic_id: fourier-backbone-landscape
title: 工业缺陷的视觉特征频带与空间定位
stage: 六库主实验完成，56,500 张有效异常图
finding: 低频在两模型六库的平均 AUROC 均超过 0.5。DINOv2 中低频在 69 个产品分层均高于 0.5，KSDD2 低频更高。
next_step: 审阅定位排序和 AP 的分歧，面积分组暂缓。
---

# 工业缺陷的视觉特征频带与空间定位

[结果与图册](REPORT.md) · [原协议和追加范围](PLAN.md) · [验收记录](results/acceptance.json) · [指标索引](results/metrics.csv)

## 两次运行的边界

这是一项冻结视觉编码器的全测试集定位评估。两库完成后用户追加四库，未改动原两库分数。数据集之间没有重新合并计算一个总分。没有执行面积分组、压缩、训练或语言模型推理。

| Run | gpu41 上的目录名 | 来源 |
|---|---|---|
| [原两库](results/runs/20261222T203609Z-gpu41-8efcbf21927445c6a0660e8610d5d7a7.json) | `20261222T203609Z-gpu41-8efcbf21927445c6a0660e8610d5d7a7` | [E009 单图清单](../E009-industrial-ad/PLAN.md) 中 test、label=1 |
| [追加四库](results/runs/20261222T204706Z-gpu41-2b657daedbbb4396ac3d7a0854fa861b.json) | `20261222T204706Z-gpu41-2b657daedbbb4396ac3d7a0854fa861b` | [本地数据适配](extension.py)，与原两库分开抽样 |

执行根目录为 `~/vtc-runs/fourier-industrial-ad/E010/`，Run ID 使用 UTC，报告日期为北京时间。各 Run 的 `config.json`、`inputs.json`、`invalid.json`、`gt.npz`、`scores.csv`、`draws-*.npz`、`output/`、`logs/` 分别保留参数、样本和逐文件哈希、排除原因、正格、逐图分数、重抽权重、带 ID 的响应图及原始日志。分片包含两库每个进程或追加每个模型首批的完整特征。其余特征可重建。记录为 gpu41 原路径可读，未制作异机持久备份。

## 输入与验收

| 数据源 | 测试异常候选 | 排除 | 纳入 | 同源组 | 产品数 |
|---|---:|---|---:|---:|---:|
| VisA 20220922 | 1,200 | 0 | 1,200 | 1,199 | 12 |
| MVTec AD 2019 | 1,258 | 0 | 1,258 | 1,258 | 15 |
| KSDD2 20230928 | 110 | 0 | 110 | 110 | 1 |
| GoodsAD | 1,659 | 0 | 1,659 | 429 | 6 |
| MVTec LOCO | 993 | 14 张全正 | 979 | 979 | 5 |
| Real-IAD 1024 | 51,329 | 34 张空掩码，1 张全正 | 51,294 | 15,641 | 30 |

- `local-measurement`。原两库的 2,458 对图像和标注重新校验 SHA-256。VisA candle 的 015 和 016 同组。追加四库校验 [34 个本地归档的 SHA-256](results/archives.sha256)，逐图计算内容哈希。GoodsAD 和 LOCO 使用随 MMAD 修订 `13e5c0e403fb9c9a09babfab20027bc03736fb97` 提供的图像与分割目录，另核对 5,557 个解包文件的 CRC 及 GT 集合。LOCO 的 14 张全正均来自 splicing_connectors。分组代理和取并集方法见 [PLAN](PLAN.md)。[坐标复验](audit_inputs.py)以逐像素交集独立检查每产品首尾样本和全部排除样本。
- [预检](preflight.py)的 576 个基函数、常量、随机重建、合成边界与单格均通过。五带系数计数为 24、75、125、175、176。常量去 DC 最大残差 7.21×10⁻⁸ 以内，所有基最大误差 3.73×10⁻⁸ 以内。真图记录见 `logs/g*.log`，带符号重建相对 L2 误差小于 1.56×10⁻⁷，RMS 对 SciPy FP64 最大相对误差小于 1.14×10⁻⁶。FP32 的非零舍入误差保留在评分输入中。
- [评分](score.py)回读所有分片并验证 SHA-256、ID 集合、唯一性、GT 顺序、有限性、张量形状。平均秩 AUROC 和按平分组计算的 AP 逐图对照 scikit-learn。[统计](summarize.py)记录配对重抽权重，抽查中位数与显式复制的一致性。[区间表](tables.py)和[绘图](plot.py)使用汇总表。热图从原始响应和 GT 重建。
- 两库使用 [extract.py](extract.py) 和 [frequency.py](frequency.py)，每卡一个模型，四卡分片。四库在 [additional_run.py](additional_run.py) 中每卡按批次连续处理两模型。初次空闲检查发现其他用户在运行，未发起前向，见追加 Run 的 `logs/initial_busy.log`。随后逐卡空闲时以休眠 CUDA 上下文衔接。按后续指示在运行中撤去全部 8 个占位进程，工作进程未变，见 `logs/standby_off.log` 和 `worker_only.csv`。统一入口仅在 CPU 端监测和重试。无权重下载、上游修改或跨机传输。
- 运行时使用的源码见各 Run 的 `src.sha256`。原两库执行后为追加队列扩展了读取和绘图接口，使用更新版 CPU 分析入口回放，原两库逐图分数和所有 CSV 字节一致。旧版保存在首个 Run 的 `src/`，回放版本在 `check/src/`。环境见两份 `*.freeze`。运行清单中的 GPU·h 按各进程启动至原两库退出或追加四库工作日志的 complete 时刻求和，含加载和预检，另列从开始占位起的用时。不作延迟比较。撤占位后，追加协调日志仅留存 2 个正常退出码，其余 6 个未记录。8 份工作日志均含 complete，3,379 个批次各领取和完成一次，6,758 个分片完整回读，结束后复查 GPU 进程为空。

## 命令

在本实验目录执行。已完成的 Run 只读。核验既有证据时使用以下命令。

```bash
source ~/vtc-envs/e010/env.sh
export BASE=~/vtc-runs/fourier-industrial-ad/E010/20261222T203609Z-gpu41-8efcbf21927445c6a0660e8610d5d7a7
export R=~/vtc-runs/fourier-industrial-ad/E010/20261222T204706Z-gpu41-2b657daedbbb4396ac3d7a0854fa861b
for d in "$BASE" "$R"; do
    (cd "$d" && sha256sum --quiet -c src.sha256 -c output.sha256 -c logs.sha256)
    R="$d" "$E010_ANALYSIS" audit_inputs.py
done
"$E010_PY" preflight.py synthetic
"$E010_ANALYSIS" preflight.py geometry
"$E010_ANALYSIS" tables.py
"$E010_ANALYSIS" compare.py
```

新一轮四库运行需重新授权，给 `R` 指定新的 Run 目录，保留上面的 `BASE`。统一入口为 `bash run_extra.sh`，会在 gpu41 筛选数据、等待空卡、执行预检和分片、评分、统计并输出到 `$R/analysis/`。本轮在用户追加指示后先启动监测，队列使用运行目录内的 `monitor.py`、`standby_initial.py`（撤占位后改为 `standby.py`）、`dispatch.py`、当时 `src/schedule.py` 的 occupied 和 log，以及 `src/additional_run.py`，后处理实际调用 `bash run_extra.sh --follow`。统一入口中的独立新启动路径 [schedule.py](schedule.py) 为 `unverified`，未另起一轮 GPU 作业验证。两库原始命令与每卡参数以 Run 记录和 `logs/coord.log` 为准。

## 收尾核验

| 检查 | 证据和处置 | 状态 |
|---|---|---|
| 结论边界 | 原两库高频方向相反。追加 KSDD2 两模型均低于随机排序，LOCO 的 CLIP 区间跨 0.5。报告将原判断限定到两库。 | verified |
| 评分与重抽 | 独立复核原两库全部 24,580 项和追加四库抽取的 1,700 项，最大绝对误差 2.23×10⁻¹⁶ 以内。六库重抽权重独立重建，库级 AUROC 和配对差区间与表中九位小数吻合。 | verified |
| 图表范围 | 原两库图轴不能容纳 KSDD2 的 AP、R 和部分 AUROC 区间。扩展轴限并逐端断言，重绘追加四库区间图。数据表未改。追加 Run 的 `replot/plot.py` 保留重绘版本。 | verified |
| 结构与日志 | 核对分片归属、源文件快照、有效图和同源组。缺失的进程退出码未回填。验收依据为完整响应、工作日志与评分复算。 | verified |
