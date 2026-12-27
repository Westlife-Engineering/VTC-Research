# C08 读出和阈值的四格对照

2026-12-26，开发 A，设计为 workspace-inference。[程序](gate_cross.py)核对 [M07](configs/M07.json) 六道二动作门，每道门分别与始终使用低动作、始终使用高动作比较。目的是辨认报警变化能否在固定视觉读出的条件下由校准阈值变化复现。只读已验收分差，无新增前向。

## 四格的含义

每个配对用 r 表示固定参考，g 表示实际门。两种参考均单独评分。按产品分别从独立正常校准分差取第 n−⌊n/20⌋ 小值 t。A 的完整读出分差 s 严格大于 t 才报警，不量化、不抖动，同分保持不报警。格名首字母表示 A 的读出，次字母表示校准阈值。每图保存四位字符串，位序固定如下。

| 位 | 格名 | 报警规则 | 用途 |
|---|---|---|---|
| 1 | rr | sᵣ > tᵣ | 固定动作原系统 |
| 2 | gr | sᵍ > tᵣ | 只换 A 的读出 |
| 3 | rg | sᵣ > tᵍ | 只换校准阈值 |
| 4 | gg | sᵍ > tᵍ | 二动作门原系统 |

**gr 和 rg 人为错配了校准与推理，绝不能部署、晋级或宣称系统性能。** 即使某图实际分派到固定参考，相同输入和分差也可能因全产品的正常校准阈值改变而跨线。位图 0011 表示两种读出在原阈值下均不报警，在门阈下均报警。对于同一选集的正例，这一救回来自阈值移动。它没有提供新增视觉证据的证明。相同位图若来自正常图则是新增误报。

## 配对计算

每库按图分别计算微小召回、全异常召回与正常误报。下列格名在公式中指相应端点的百分数，所有差值为百分点。对任一端点，误报方向保持为门减参考，正值表示更多误报。

| effects 项 | 计算 |
|---|---|
| readout_first、threshold_first | gr−rr、rg−rr |
| full | gg−rr |
| interaction | (gg−rg)−(gr−rr) |
| readout_last、threshold_last | gg−rg、gg−gr |
| readout_mean | ((gr−rr)+(gg−rg))/2 |
| threshold_mean | ((rg−rr)+(gg−gr))/2 |
| mean_sum | readout_mean + threshold_mean |

原始点和每次有效重抽都要求 mean_sum 等于 full，按双精度容差检查。等权平均是两种施加顺序的对称记账，不能把两个边际区间相加，也不能解释为唯一的因果贡献。正负变化可能互相抵消，须同时查看报警位图、同图救丢和正常误报。

沿用 [paired.py](paired.py) 的 seed 42 两个独立子流，开发与校准各自在产品和组内标签组合内整组有放回抽原组数，共 2,000 次。组内所有图共用重数，各门、各参考、所有格共用索引。每次重定两个阈值，先按库合并产品计数再相除。点估计、配对百分位区间和有效次数逐项报告。空端点留缺。区间仅用于既定样本、既定支持库和已选择规则的回顾性诊断。

## 逐图证据与核验

使用 [match_gate.py](match_gate.py) 的字段核验并额外保留原行和选集指纹。输入按名限定 R01 的固定动作、G06 和 G07 的二动作门。所有预测须属于同一对清单，逐图核对角色、图像 SHA、提示和视觉签名、原始位置、192 个优先序和升序格号、压缩后位置、掩码命中和 Yes、No、分差。门必须采用登记的分支对应动作。若仅优先序有别、实际输入选集相同，仍要求读出完全相同。每一门与每一固定参考均独立计算。

- summary.json 的 rows 共 72 行。逐库、门、参考和端点报告 alarms 四格报警数、cells 四格率和 effects 全部差值。images 与 groups 是端点分母。rescued、lost、changed_groups 是 rr 到 gg 的救回、丢失及至少改变一图的组数。正常图按消除误报为救回。rescued_same_set 与 lost_same_set 只计同选集的子集。transitions 给 rr_gr、rr_rg、rr_gg、gr_gg、rg_gg 五个方向的相同计数。
- recalibration 按先换读出再换阈值计算。若 gr=rr 且 gg≠rr，阈值新增一次变化，计入 created_rescue 或 created_loss。若 gr≠rr 且 gg=rr，阈值抵消一次变化，按原变化计入 canceled_rescue 或 canceled_loss。逐项要求完整变化数等于换读出后的变化数加新增减抵消。
- details.json 按产品保留相同四格分析，thresholds 给出两阈及门减参考阈值的配对区间、升降方向、校准图和组数、两边精确同分和严格超过阈值的图数。阈值以原分差为单位。
- patterns.csv 按库、产品或 ALL、门、参考、端点、H/L、同选集与否以及四位报警字符串展开，包括零数格。导入时请将 bitmap 指定为文本，以保留前导零。stratum_images、stratum_groups 对应同一 H/L 与选集状态分层，endpoint_images、endpoint_groups 对应整个端点。一个多图组可能跨格，因此各格组数不能直接相加。微小也是全异常的一部分。
- cases.jsonl 每张 A 图每对一条，仅留运行端。记录 ID、组、图像 SHA、分支、分差及阈值升降、四位报警、原始预测行与选集 SHA。prediction_sha 按原始 JSONL 行去除末尾 CR/LF 后的字节计算，set_sha 按 192 个升序原格号的小端无符号 16 位字节计算。不同臂即使使用完全相同的选集和读出也会因元数据不同而具有不同原行 SHA。
- audit.json 记录来源、清单、逐分片哈希、输出哈希与核对次数。所有四格独立计算完成后才读取 [S06](results/S06/pairs.csv) 与 [S07](results/S07/pairs.csv) 的轻量表，按原表七位有效数字核对 full、readout_first 的点差、区间与有效次数，并精确核对两向变化、变化组数和分母。任一不符均拒收。该复核使用相同预测和统计协议，不增加独立证据。

## 执行

正式入口为 `source env.sh && "$PY" -B study.py configs/C08.json`，编写时未运行（unverified）。配置沿用 M07 的六项 comparisons、样本、来源和种子。程序、审计依赖、对照表和产物清单见 [C08 配置](configs/C08.json)。

合成检查在 E003 目录执行。

```bash
source env.sh
(
  flock -sn 9 || exit 1
  CROSS_STRESS=1 /usr/bin/time -f "elapsed %e rss_kib %M" taskset -c 56-59 "$PY" -B -m unittest -v test_gate_cross
) 9<"$R/locks/timing.lock"
```

七项 CPU 合成测试通过。独立对表时，首次构造的测试输入未区分开发元组与校准标量，随后发现夹具的臂顺序与声明不同。按正式评分器的输入约定修正后，随机合成数据的全部对照与原评分器一致，故意改动一个区间上界能触发拒收。另核验同选集救回、误报方向、阈值抵消、空端点、交互、分组和预测行哈希。全尺寸项采用 27 产品、2,381 张模拟 A、9,840 张模拟校准和六道门。整套测试约 6 秒，最大 RSS 约 126 MiB，供 CPU 资源估计。规模项未包含真实预测的读取和验签。
