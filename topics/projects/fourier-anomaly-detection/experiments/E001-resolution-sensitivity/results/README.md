# E001　轻量结果与复核

[离线交互页](explorer.html) · [实验报告](../REPORT.md) · [冻结口径](../PLAN.md) · [数据分母](../P0.md) · [执行手册](../RUNBOOK.md) · [Run 清单](runs.jsonl)

本目录从同一轮运行提取验收结果。数值为 gpu41 的 local-measurement。比例为 0–1，差值为候选减基线。乘 100 后分别得到百分数与百分点。时间单位为秒，内存与临时盘单位为字节。缺测留空。P1 仅验流程，表中不列质量。P2a 三类仅报点值与计数。P2b 七类开发按类等权选档。P3 先分库，再两库等权，类别在各自库内等权。P2a 和 P2b 存在重用，不能将两者相加。P2b 和 P3 共用 Real-IAD 的参考和校准集。

## 从结论查到证据

| 要核对的内容 | 表 | 读法 |
|---|---|---|
| 冻结档和确认判定 | [evidence.json](tables/evidence.json) | 选档锁、实际判定、复核数量、阶段输出目录及验收摘要。对应 [Run 验收](acceptance.json) |
| 每类的每个读出 | [scores.csv](tables/scores.csv) | 按 stage、category、arm、ref、support、layer 组合定位。主视觉为 M 参考、ref 工件、16 层。lang 的召回和误报来自首位分差独立校准。balanced_accuracy 和 invalid_rate 来自生成。peak_ 为最高单格重新校准的对照 |
| 逐类差值 | [paired.csv](tables/paired.csv) | 16/H-U 为固定 M 参考的 H 减 U。reference/H-U@H 改为固定 H 参考。support/H-M@ref2 改用第二张 M 参考。layer/H.merger-32_pool 比较同格下的 merger 与 32 层分数 2×2 最大池化。common、base_only、candidate_only 为图数 |
| 配对汇总 | [macro.csv](tables/macro.csv) | equal_class 是参与类等权，a2 和 real 是库内类等权，equal_dataset 是两库等权。参与者见 participants。同一比较内按指标固定参与类 |
| 改对或改错 | [changes.csv](tables/changes.csv) | threshold 使用校准报警，answer 使用生成答案。all、tiny、positive、normal 有包含关系。changed_groups 少于 5 时仅描述。zero_new_error_upper_95 为零新增错误时的独立组单侧上界 |
| 光照与答案偏置 | [lighting.csv](tables/lighting.csv) · [answers.csv](tables/answers.csv) | A2 的 standard 与各光照分列，other_pooled 为其余光照合并值，不应重复加总。Real-IAD 只用 C1。yes、no、invalid 是生成文本解析后的图数 |
| 原图与缩放 | [shapes.csv](tables/shapes.csv) · [components.csv](tables/components.csv) | rows 是查询图合并后位置数，patches 为之前的网格总量，mixed、padding、valid 按步长分列。tiny 按整图并集。vanished 按 8 连通域计，some_vanished_images 含全部消失的图。对比度差为还原后域内外 RGB 距离减源图距离，仅用外环有效的域，未按面积加权 |
| 判分和生成时延 | [timing.csv](tables/timing.csv) · [resources.csv](tables/resources.csv) | vision 从内存 RGB 到视觉图分，first 到首位分差，generate 到贪心短答。每张查询图或双图问题算一次请求。pooled 对所有正式重复取分位数。时间含预处理，读盘解码与哈希核对在外。建库摊销为 P50 加建库时长除以复用次数。分段是额外同步的单样本诊断，不能用其和代替正式时间 |
| 分轮诊断 | [rounds.csv](tables/rounds.csv) | rep_0 至 rep_3 为正、反、正、反四轮的 P50。omit_i 为只去掉第 i 轮后重算的 P50，用于诊断时间波动。正式数据全部保留，选档用完整 P50 |
| 尝试和硬件 | [attempts.csv](tables/attempts.csv) · [Run 原始记录](runs/) | UTC、GPU 序号和 worker 实测用时。主进程退出和恢复、环境、原始路径见 Run JSON。GPU·h 为各 worker 从创建到退出的实测墙钟之和，含载入、探针与 Profiler，排除独立占位进程及纯 CPU 阶段 |
| 独立复算 | [pixel-check.csv](pixel-check.csv) · [interval-check.csv](interval-check.csv) | 前者列 68 项主读出原图像素 AP 的复算值与原值，差为复算减原值。后者列 528 项微小召回、全异常召回、误报差值及两端分位数三者中最大绝对误差 |

`lo` / `hi` 为按类及正常、微小、其余异常分层的场景或工件配对重抽样 95% 分位区间，`draws` 为有效次数。固定类别、参考和校准集。零宽区间不证明等效。视觉原图像素 AP 的点值均为精确同分排序，只有固定 M 参考的第 16 层 L/M/H/U 之间计算像素 AP 差区间。`px_histogram_ap` 仅校核 65,536 箱的误差，`px_bootstrap_method` 表明重抽样方法。直方图值和精确值相差超过 0.001 时按计划走精算。无重抽样的读出标为 unavailable，点估计仍可用。

## 本机回查

从 [Run 原件](runs/) 中取 inference 记录的 artifact_uri。在 gpu41 打开相应路径，先看 complete.json 与各阶段 accepted.json。scores 指向该阶段的 summary.json、按类的 class.json、components.jsonl 和曲线。每项任务的 passed.json 指向成功 attempt。质量的 vision.jsonl 和关联 npz、language.jsonl、计时的 times.jsonl 以及 profile-*.json 都有验收摘要。完整图像、逐图输出、运行缓存和长日志只在执行端。SHA-256 用于同机回读，未据此宣称异地持久化。

[独立核算](../audit_results.py)从原始标量重新定阈值，直接配对正负图计算 I-AUROC，在各正例分值累计 I-AP，逐图复算报警与回答变化。也核对所有像素分母、验收文件树、锁定顺序和实际工时。[像素核对](../tests/check_real_ap.py)共用图像还原及掩码读取，使用独立的负例像素排序和二分查询计算 AP。[区间核对](../tests/check_intervals.py)按相同随机流直接对组内报警差加权，重建主要召回及误报差区间。[导表](../export_results.py)和[作图](../figures.py)均不改原预测。
