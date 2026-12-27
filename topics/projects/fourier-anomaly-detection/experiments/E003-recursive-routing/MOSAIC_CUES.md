# D97 宏格细化与缺陷覆盖

Tier 2 静态实现，未运行、未验收。研究假设、判据与边界见 [R97](records/R97.md)。下列公式和接口属于 workspace-inference。D97 只评估细分辨率预算落点。所有格仍保留视觉表示，缺陷未获细化时也可能在粗表示上可见。此处不产生检测分数，不用覆盖率替代召回、质量、物理提速或部署结论。

## 单图路径

[mosaic_cues.py](mosaic_cues.py) 只依赖 Pillow 和 NumPy。选择器只接收当前图像像素、方法名和预算。共享视图调用示意（unverified）。

```python
from mosaic_cues import views, cues, choose
v = views(rgb)
scores = cues(v, methods=["residual"])
fine = choose(scores, "residual", k=16)
# In the R97 worker, pass v and fine to mosaic_tower.prepare(host, v, fine).
```

- `rgb` 是 RGB PIL 图。两个视图分别从原图直接 PIL BICUBIC 到 672² 与 336²，返回顺序固定。直接传原图给 `cues` 会在内部生成同一对视图。独立实际计时时视图、所需统计、排序、位置打包和所有同步都在单请求内，按方法只算所需量。离线同时算八法仅供核验。
- 分数为 12×12 FP64，布尔选择矩阵同形状。左上角开始，原号为 12×行+列。宏格对应 672 视图的 56×56 像素。每格粗表示一行，选中则换成四行，k=16 得 192 行。k=8 与 32 从同一排序取嵌套前缀，分别 168 与 240 行。三者只查敏感性。
- 亮度用整数 299R+587G+114B 存千分之一灰阶。低分辨率 RGB 用 PIL BICUBIC 回到 672 后再算亮度。对每格取最大的 32 个非负像素量作均值，恢复灰阶单位。32 是 56² 的 1% 向上取整。下表的“峰均值”均指此运算。差分先在整张 672 图上算，图像边缘复制，允许跨宏格。
  
| 方法名 | 优先级 |
|---|---|
| residual | 两尺度亮度绝对差的峰均值 |
| gradient | 向右和向下的一阶绝对差逐像素取大，再取峰均值 |
| curvature | 横向和纵向中心二阶绝对差逐像素取大，再取峰均值 |
| chroma | 对 R−Y、B−Y 求两尺度绝对差，逐像素取大，再取峰均值 |
| contrast | 格内 672 亮度的总体标准差，整数一阶、二阶矩后开方 |
| uniform | 固定格号 (1+3i,1+3j)，i,j 从 0 到 3，i+j 为偶数的八格先取。32 格另加 16 格各向右下偏一格。分数只是编码此顺序的固定数 |
| shift | 原 residual 选中格向右循环移六列。分数同移，严格按移动前原号破并列 |
| local | residual 除以相邻有效八格 residual 中位数，剔除本格、无环绕，分母下限一个灰阶 |

`ranking` 返回完整格号序，降序同分取小号，shift 在平移前破同分。即使全图同分，shift 仍是 residual 选中形状的平移。uniform 的分数编码与同分统计没有图像统计学含义。chroma 全零导致按位置破同分，须连同 uniform、位置统计和同分数量解释。

## 输入与几何复核

[mosaic_cue_study.config()](mosaic_cue_study.py) 交给 [study.py](study.py) 按 analysis 注册，父 R01，`samples=["A"]`，预留 500,000,000 字节磁盘空间。共用注册流程复核父证据文件哈希，D97 不解析预测，不开支持、校准或 B。再核父样本锁、[A 清单](SPLIT.md)、每产品总图和组及分母、文件和 RGB 像素 SHA-256、尺寸与身份。正常图核零声明。异常掩码核文件 SHA-256、原始尺寸、非零面积、真值和 400×面积严格小于图像总像素的微小定义。沿用 [历史掩码审计](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/audit_inputs.py) 的调色板与通道规则。

每张图先冻结所有方法排序，再读掩码。像素按原图单位方块与宏格交叠面积分配，不缩放掩码，不用像素中心取整。宽 W 的第 x 个像素在放大 12 倍的坐标中为 [12x,12x+12)，各格宽 W。横纵整数重叠长度相乘，得到 1/144 原始像素单位的面积。所有格合计必须为原面积的 144 倍。重算 24×24 格并按 2×2 合并，换单位后逐格整数相等。另核 24×24 与 [历史独立分量投影](../../../industrial-visual-routing/experiments/E003-industrial-quality/defects.py) 的支撑集和面积，以及历史 INTER_AREA 容差。任何不符中止。

## 输出与读法

逐图记录和详表仅留执行端 Run 的 `out/`。所有维度均为 A。主端点在 coverage.csv 按各库筛选 `product=ALL, size=tiny, scope=all, k=16` 后读 `half_rate`。正常及异常按图统计，`images` 为图数，`groups` 为不同原组数。tiny、other 互斥，anomaly 是二者并集，normal 不进覆盖分母。空组保留零分母、指标空白。分库另以 `scope` 区分 672 图 RGB 三通道逐像素全等的 gray672，以及色度重建量全零的 zero_chroma，各列其补集。两种划分可交叠。跨产品或跨 scope 不能直接累加重叠行。

| 文件 | 字段和单位 |
|---|---|
| observations.jsonl | 原序身份、文件及像素哈希，views_sha 按高低视图分别对 RGB 字节 SHA-256。scores 各法 144 原格分数，order 各法前 32 位格号，area144 为逐格整数缺陷面积。按已落盘内容重新核对同分、平移、排序、面积和身份后汇总 |
| coverage.csv | any、zero、half、complete 为正面积、零面积、至少一半、全部覆盖的图数。half_rate 为逐图比例，coverage 为逐图覆盖份额均值。hit144 和 total144 的比值可另算像素合并份额。touched 和 refined_touched 是缺陷涉及、获细化的缺陷宏格总数 |
| pairs.csv | candidate 恒为 residual，reference 为每项其他方法。changed 为集合变化图数，moved 是每图单侧挤入格数之和，common 为共有格总数。in_cells/out_cells 为缺陷格的挤入/挤出，in144/out144 为对应面积，mean_in/mean_out 为逐图份额均值。improved、worsened 按同图覆盖严格增减。各事件 gain 指仅候选发生，loss 指仅参照发生，zero_gain 表示新增零覆盖。half_delta 和 coverage_delta 均为候选减参照 |
| random.csv | 无放回等量随机的逐图期望再取平均。any、zero、complete、coverage 均为 [0,1] 份额。half_mc 及 half_mc_se 分列估计与模拟标准误 |
| leave_product.csv | 按库、预算、异常分层和参照逐一排除产品，images 为剩余图数，列事件双向差和份额差。excluded_images 为零表示该层原本缺该产品 |
| summary.json | R01 父验收、A 样本哈希、图数、软件版本、排序模拟前缀哈希和各表行数等 |

coverage.csv 另列格选择集中度和边界。mean_edges 为单图选中格的横竖无向相邻边数均值，不环绕。随机期望为 264k(k−1)/(144×143)。positions 是 144 格入选图数，max_frequency 是最大格入选率。hhi 将格频数除以图数与 k 之积，再取平方和。repeat_fraction 是该层所有不同图对交集占 k 的均值，少于两图留空。tie_images 计边界同分跨选中与未选中的图数，flat_images 计全平图数，tied_selected、tied_total 为边界同分的入选和全部格数之和。

若 d 格承载非零缺陷面积，则随机零覆盖概率为 C(144−d,k)/C(144,k)，全部覆盖为 C(144−d,k−d)/C(144,k)，非法组合按 0，任意覆盖取零覆盖补数。平均面积份额为 k/144。半覆盖按 PCG64(42) 生成 8,192 个 144 格排列，所有图共用同一批排列的 8/16/32 前缀，恰半算命中。每个排列先算组内逐图平均命中率，再对这些排列求均值和样本标准差除以 √8192。此标准误仅描述模拟误差，不表示跨样本泛化。

逐表核对嵌套前缀与覆盖单调、事件分母、各产品与条件分层合计、挤入挤出守恒、删产品差值及 CSV 回读。[合成测试](test_mosaic_cues.py) 覆盖手算差分、并列、错位、双尺度复用、面积边界、零缺陷、坏输入、半覆盖和跨表核对。命令 `"$PY" -B -m unittest -v test_mosaic_cues` 为 unverified，仅在既有执行规则允许时使用。
