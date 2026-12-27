# G78 · 以查询内部的相对位移判门

[决策卡](records/R78.md) 固定两种拆分和四个判据。[数值内核](ALIGNMENT_CORE.md) 负责 24×24 双轴循环、峰值并列和盲移。本文说明重放与验收。当前为 Tier 2 静态实现，测试及实测待验。

## 分派与对照

`alignment_gate.config()` 供 `study.py` 注册 CPU replay。程序读取唯一参数 study.json。八臂按 `r78_{group}_{rule}` 命名，先 late 后 split，每组按 pair、cheap、upper、single 排列。唯一新判门入口 `evaluate(d)` 接受原始 FP32 四场，顺序为 merger、8、16、24。late 合并 merger 与 24，split 合并 merger 与 8，另一组取剩余两层。每个位置读 X(i)+Y(i+δ)，Fδ 取两个不同位置的最高值之和。计算用 FP64。

- pair 取 F₀ ≥ 最大非零位移分数，cheap 只与两组各自第一峰对齐时的分数相比，第一峰并列取最小格号。
- upper 要求 F₀ 达到两组各自前两格之和的总和，single 要求两组最高格集合有交集。内核检查 upper ⇒ pair ⇒ cheap。
- 真值走 H 的 UB，假值走 L 的 LF。每条都取同图 R01 的真实 192 格请求与读出。只平移比较用的场，LM 行、位置和格序沿用原动作。
- 盲对照先把 Y 前移 12 行，再在新坐标系判门。盲移只列分派差异。历史 UEN 阈值独立用于身份核对和分派对照。新门不读阈值、历史分支、角色或标签。仍需完整正常库的四层距离和原协议的独立报警校准。

## 来源与核对

1. `PRED` 为 R01、G06、G60、G64，`PARENTS` 另含 D09 和 Q09。检查清单哈希、父回执与交叉依赖、R01 协议及 prompt 索引，按 R01 图号顺序严格对齐四套预测，拒绝漏图、重复和错序。
2. 支持按 D09 认证的每产品 `normal.npy` 整图留一场回看。核对 Q09 图号、图像与视觉哈希、顺序、G64 全层场指纹，以及 G60 和 G64 的中位数、MAD 和截断八倍关系。支持的 Q09 maxima 为空。844 图不写预测，不拟合新参数。
3. A 和 calibration 通过 `layer_drop.query_maps` 还原 Q09 全场，逐图核对 R01 P61、G06 原门场哈希及两条动作的请求、选序、读出和复用来源。两组 F₀ 均需与 `two_peak.peaks` 相等。以冻结原阈复原 G64 的 `r64_all_ub` 和八倍尺度 G60 的 `r60_uen`，要求整行一致。另按产品、角色回验原高侧人数。
4. 每产品、每角色清单首图逐组用 `alignment_core.reference` 独立滚动并排序所有位移，核对整份判据与诊断。共 81 张、162 次。该检查独立重算位移分数，复用同一判据解释。合成测试覆盖常量场、盲移反转、历史记录损坏与图号错序。

## 输出

- `predictions.jsonl` 预计 8 × (2,381 + 9,840) 条。同图同场的 `signals` 保存该组全部判据、位移、峰数和分数，另有 `maps_sha`、`group`、`rule` 与来源字段。
- `dispatch.csv` 以 dataset、product、role、size、group、rule、arm 分层。分母 n，实位、盲移及 UEN 高侧数分别为 high、blind_high、uen_high，对应比例为 high_rate、blind_rate、uen_rate。up_from_* 表示参照低而实位高，down_from_* 反向，两者之和除以 n 为不一致率。
- `geometry.csv` 每个 group 每图只计一次。分数与峰数列给总和，mean_ 前缀给每图均值。gap 为 F₀ 减最佳非零位移，cheap_gap 为 F₀ 减第一峰对齐位移，upper_gap 为上界减 F₀。tied_*、align_zero、blind_align_zero、pair_strict、shared_many 及三种规则差异均是图数。格号与位移编号不作求和。
- 两表均按库另列 product 为 `*` 的汇总，汇总与逐产品只选其一。A 按 normal、tiny、other 分层，另外两种角色以 support、calibration 作 size。跨层合并应按计数和分母重算比例。
- `summary.json` 记录覆盖、回放次数、盲移和验收规模，`audit.json` 记录父回执、清单与其它输出指纹。G78 无新增 LM 前向，不能据 CPU 重放推断在线时延，也不对盲移报告报警效果。
