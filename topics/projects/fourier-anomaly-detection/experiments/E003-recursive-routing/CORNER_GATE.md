# G62 · 同相与交错取角的配对回放

[R62 预案](records/R62.md) 检验等量参考行在三层之间选相同位置或不同位置的影响。机制解释属于 workspace-inference。G62 使用 [Q62 实际距离场](CORNER_PROBE.md) 和已验收读出，在 CPU 上回放，未引入新的 LM 输入。

## 映射与身份

`corner_gate.config()` 提供冻结配置。按 j 为 0 到 3，Cj 的 8、16、24 层依次取 (j,j,j)，Dj 取 (j,j+1,j+2) 模 4。所有下标零起，merger 场不变。主配对 `PAIRS` 依编号取 Dj 对 Cj。每个相位独立拟合和分派。四相等权配对和分组重抽在下游完成，不合并预测。

- 核对 CPU 与 GPU 父回执和清单。按产品核对 D09、D22 的原支持图序、完整留一场、原库和各层张量摘要，逐层对齐 j0 与 cycle 的支持行号哈希。支持图沿原图号整图留出，使用全体 n 张留一正常图估计各臂层中位数、MAD 和 PKB 位置尺度。Dj 每一层的位置和尺度还必须与使用相同相位的对应 C 臂精确一致。C0、典型行、整图及原完整库的支持拟合与 G22 对应结果核对。
- Q09、Q22、Q62 逐图比对产品、角色、图像、支持图号、视觉及提示签名。Q62 还要匹配 Q22 三个原始查询哈希，C0 四图与 Q22 cycle 字节相等。对 A 及独立校准，从 Q09 恢复完整四图，复核 G06 四门。沿用 [原 PKB 及 LF/UB 公式](WIDTH_GATE.md)，阈值 1.255 保持不变。由门决定取 R01 哪条 192 格动作，禁止将分数、标签或掩码用于选择。C0 更换臂名后与 G22 cycle 预测整条核对，典型行和整图对照同样逐字段比对。
- `predictions.jsonl` 只包含 8 × 12,221 = 97,768 条新臂记录。`fits.json` 保存逐产品的场摘要、相位和拟合。`summary.json`、`audit.json` 记录覆盖、复核和来源。两张表均按 dataset、product、role、size、arm 分组。A 按 normal、tiny、other 分层，support 和 calibration 各自单列。每臂支持 844 张、A 2,381 张、校准 9,840 张。G22 典型行及整图按同一分母列出，phase 为 −1。

## 几何诊断

`cells.csv` 的 grid 包括全部 576 格，peaks 固定为原完整库四场标准化均值的最高两格，同分取小格号。分别以 cells 即 576 或 2 乘图数为位置分母。逐层误差 e_t 用该臂减原始距离再除原完整支持拟合的该层 MAD，两端用同一尺度。误差保留符号。考虑支持图 CPU 与 GPU 路径及分块的微小差异，原距离差小于 −1e−5 拒收。每张图、每层、每格核对四个 D 值为四个 C 值的指定排列，连同原尺度误差逐项核对，故一阶和二阶边际相同。

- `error_8` 等为误差和，`square_8` 等为平方和，`same_8`、`negative_8` 等为全等和负误差计数。
- `marginal_sq` 累加三层各自平方之和。三个 `cross_8_16`、`cross_8_24`、`cross_16_24` 分别累加对应误差乘积，`cross` 取三者总和。每格核 `total_sq = marginal_sq + 2 × cross`，左边为三层误差相加后平方，再分别按桶求和。
- 完整 merger 贡献零误差，合成场以四层均值计算。`error` 为合成误差和，`square = total_sq / 16`。合成 MSE 取 `square / cells`。同桶跨四相先汇总再作 D 减 C，MSE 的差只来自交叉项。该等式适用于原尺度下的几何量，不约束各臂重拟合后的分派。恒等式用汇总前 FP64 检查，CSV 沿用表格输出精度。

## 分派与两峰

`gates.csv` 沿用 G56 的门转换、实际读出、库存与两峰定义。原两峰位置上三层原距离都相同记 `same_peaks`，独立重排后落在原两格的数量记 `overlap_peaks`，分母为 2 × images。两格同时保持、集合相同、顺序相同及最高格相同按 images 计率。无前缀重排使用固定原尺度，`refit_` 重排使用逐臂重拟合。score 相关项按 score_images 统计，支持图不含读出。

`original` 比较全库原门与最终分派，`projection` 比较原门与仅换场的固定拟合，`fixed` 比较固定与重拟合结果。`typical`、`whole` 从对应 G22 门出发，`paired` 仅在 D 行比较同号 C 与 D。每组按图统计起点 high、换门 changed、上行 up、下行 down。

阈附近以绝对门距 ≤ 0.1 描述。`original_near_cut`、`fixed_near_cut`、`near_cut` 分别统计原门、固定拟合、最终门附近的图数。以原门附近图为分母，`original_near_changed/up/down` 记录最终门相对原门的变化，`paired_original_near_changed` 记录同编号 C 与 D 的异向分派数。`paired_near_changed` 则限于对应 C 门附近，分母取该 C 行的 near_cut。另列最终门距 ≤ 1e−10 的 near_tie。上述带宽仅用于描述，独立报警校准另行评分。

合成入口 `test_corner_gate.py` 覆盖相位错位、跨层交叉项、原峰固定、微小负偏差、支持图身份、阈附近计数和 G22 读出篡改。静态准备阶段，测试及实测均为 unverified。
