# G84 · 只在两格补查缺失层

[预设](records/R84.md) · [回放](pin_gate.py) · [配对设计](stage_pin_gate.py) · [合成检查](test_pin_gate.py) · [完整门](TWO_PEAK.md)

本页记录 Tier 2 静态设计。执行与质量以单独登记的回执为准。所有组合固定每图 192 个原格、原顺序与位置，低侧为 LF，高侧为 UB。复用同一查询的真实首分，零次新增 LM 前向。

## 固定提名与反证

输入为 FP32 原始距离图，通道顺序是 merger、8、16、24。令 T 为四图逐格 FP64 和，F 为两个不同格的最高及次高值之和。先用基础场 X 取得其两个最高格 I，同分时原格号较小者优先。b 用 X=A+d8+d24，a 用 X=A。每个缺层在提名格上保留原有四个子行各自检索再取格内最大距离的定义。

| 模式 | 分派用的标量 | b | a |
|---|---|---|---|
| base | F(X) | r64_no16_ub | r84_a_base |
| pin | I 上 T 的和 | r84_b_pin | r84_a_pin |
| shift | F(X) 加上缺层在 (I+288) mod 576 的和 | r84_b_shift | r84_a_shift |
| upper | F(X) 加上各缺层分别求出的两峰和 | r84_b_upper | r84_a_upper |
| full | F(T) | r64_all_ub | r64_all_ub |

两项 r64 原臂只逐行回验。G84 新增七臂，各有 12,221 条。A 单场不使用历史 merger-only 的标准化与动作逻辑。upper 保留每个缺层的两个峰值，允许不同格，全图检索代价仍在。shift 不改变提名、查询数、最终给 LM 的空间坐标规则。

`nominate` 只接收 X 所需的通道。`complete` 只接收基础分和每个缺层的两个距离。理论上 b 读取 8、24 层各 2,304 个查询子行和 16 层 8 个，a 只需各中层 8 个，均另查完整 merger。现有 Q09 先全查再回放，实际带宽、常驻量、计算和时延均不能由这些计数推断。

## 验收与分解

- 按 `study.py` 登记 G84。直接父为 R01、G06、G60、G64、D09、Q09。检查回执、交叉来源、角色清单、R01 提示索引、图号和视觉签名。按 R01 顺序同步四个预测流，复原 G06 两动作来源和 G60 的八倍等权统计，整行回验 G64 的 full 与 b base。G84 用 `binary_inputs.copy_action` 保留同图实测动作、顺序、选集、位置、首分与来源。
- 正常支持共 844 张。以 `two_peak.prepare` 验证 D09 认证的整图留一场和 Q09 顺序，并核回 G64 两臂的留一指纹、正常中位数、MAD、截断与分派。每个产品、每个方案单独拟合 `cut = median + 1.255 × 1.4826 × MAD`。严格使用 FP64，等于截断走 H。校准与开发图不参与拟合。原报警线仍按独立正常组的经验 95% 分位、严格大于报警。
- 两组各自逐图核对 `base ≤ pin ≤ full ≤ upper` 及 `base ≤ shift ≤ upper`。F(T)−F(X) 精确拆为 boost = pin−base 与 move = full−pin。shift 可能高于 full。每产品每个查询角色的首张图另从 Q09 取提名子行，先转距离、再逐参考取最小、四子行取最大，核对 pin 和 shift，共 54 张。
- 固定 full 或 base 的同一门限 c，若 pin ≥ c 可证明 full 走高，若 upper < c 可证明 full 走低。其余为未决。只有前者可由提名两格给出，后者需要各缺层全查。各门重拟后不要求分派嵌套。这些核对与最终报警阈的交叉分析分开。

## 文件与读法

`predictions.jsonl` 中 `maps_sha` 为 Q09 全场证据指纹。`base_sha` 标识提名通道，`nominees` 为两格原号。`supplement_ids` 按缺层顺序记录各自的两个查询格，`supplement_sha` 为对应 FP32 值的连续字节指纹。纯 A 臂的后两项为空列表和 null。upper 的格号是全场最值的事后位置。原动作 LM 签名另存。`fits.json` 以产品为键，gates 下按臂保留支持分数指纹、中心、MAD、cut 和支持高侧数。`summary.json` 汇总覆盖与来源，`audit.json` 绑定清单和文件。

两张 CSV 均按 dataset、product、role、size、group 分层。group 为 b 或 a。size 在 A 内为 normal、tiny、other，其余角色与 role 同名。product 为 * 的行已经合并该库产品，勿与逐产品重复累加。

- `geometry.csv` 中 n 为图数，原值与增量为求和，mean_ 前缀为每图均值。common 为两对格号交集累计格数，hit0、hit1、hit2 为相应图数。hit_first、hit_second 以完整场的峰为准。top_tie 为一二名并列，edge_tie 为二三名并列。upper 的并列计任一缺层。moved_no_loss 记录位置集合不同而 move 为零。at_base_ 和 at_full_ 后的 boost_cross、move_cross 分别为两个非负增量使判门由低至高的次数。unresolved 包含 move_cross 与 unresolved_low。move_on_misses 是完整判高、pin 判低时的 move 合计，除以对应 move_cross 才是条件均值。
- `dispatch.csv` 另列 arm 和 mode。high 为本臂重拟后高侧数。base_ 和 full_ 指各自参照。fixed_up/down 为替换分数保留参照门限的翻转，refit_up/down 为进一步重拟的翻转。up/down 为最终相对参照的两向数。canceled 是两次翻转相抵的图数。两组下的 full 是同一个见证，不能作为独立重复。

`stage_pin_gate.py` 生成 G84、S84、S84_design 和 I84。S84 按 [配对协议](STATS.md) 同步重抽 2,000 次，分组重估独立正常报警线，交互为 (b pin−b control)−(a pin−a control)，control 分别为 shift 和 upper。I84 回验事件、位置、读出、固定父报警线与重校准的影响。三项预留依次为 1.5、3、0.2 GB。B 不使用。
