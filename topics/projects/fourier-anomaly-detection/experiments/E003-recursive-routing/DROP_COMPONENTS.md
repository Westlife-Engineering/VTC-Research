# D61 · 单张删除后，层间相对尺度和支持分布各影响什么

Tier 2 静态实现，执行未验证。[设计](records/D61.md) · [实现](drop_components.py) · [合成测试](test_drop_components.py) · [单删定义](DROP_REFERENCE.md)

## 指标换算

四个通道的逐格距离为 d₀、d₈、d₁₆、d₂₄，0 代表始终查全库的 merger。原 PKB 的各层中心 cᵢ 和 MAD sᵢ 取支持查询及所有格的联合统计量。令 wᵢ=s₀/sᵢ，w₀=1。每格 T=Σwᵢdᵢ，C=Σwᵢcᵢ，则原标准化四通道均值场为 (T−C)/(4s₀)。使用原最高、次高两个格的数值，允许并列，两格必须不同。

    F(T) = 5 max(T) + 11 second(T) + mean(T)
    PKB 原始标量 = (F(T) − 17 C) / (64 s₀)
    τ = median(F_support) + 1.255 × 1.4826 × MAD(F_support)

仿射系数 64s₀ 为正。查询与支持的 C 一致时，平移项被减中位数消去。无 MAD 下限影响时，原分派等价于 F(T) ≥ τ。系数、运算顺序和 MAD 下限来自 [policy.py](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py) 的 location_scale、pooled_risk 与 policy。实际代码经 gate_replay.old 引用已锁版本。比较 τ 时保留相同的 merger 坐标单位。任意更换 W 会改动查询的 T，也会改动支持分布，不能只看 τ 位移推断门变化。

- 每层原有尺度和原 PKB 的末端尺度须严格大于 1e−8。另核对每个 W、N 所得 MAD(F_support)/(64s₀) 也严格大于该下限，包含两种交叉情况。任何一项触线即终止等价复算。
- 两种真实拟合分别核对中心与尺度的仿射关系。查询在 D54 四角重建标准化风险，误差容限为绝对与相对各 1e−10，分支必须完全相等。统计到门限的最小绝对距离，以该产品原始 MAD(F_support) 为单位。门限比较不使用宽容区间。
- 固定 W 时，删图库的距离各格不降，查询 F 和支持 F 不降，故改 N 后中心亦不降。MAD 和 τ 的变化无固定符号。固定 W 和 N 时仅改 Q 不应产生高转低。

## 交叉与逐图验真

每个产品都遍历原供体。新参考在三个中层同步去掉该身份。merger 全量、n 张原支持留一查询、原动作和读出保持。所有 q、w、n 均为 0 表示保留原条件，1 表示采用删除条件。Q 作用于 A 和校准的查询距离，W 作用于层尺度比例，N 作用于估计 τ 的支持距离。同一 W 必须同时作用于查询与支持，且每个 W、N 都重算支持 F 的中位数和 MAD。

| 条件 | 对应 D54 |
|---|---|
| q0w0n0 | parent |
| q1w0n0 | search |
| q0w1n1 | fit |
| q1w1n1 | both |

八角外，每一 Q、W 再加 ncenter 和 nmad。前者使用 N1 的中心和 N0 的 MAD，后者使用 N0 的中心和 N1 的 MAD。共同基准是对应的 q、w、n0。每个删除情形与每个条件均独立重估产品报警阈值，同时固定原 q0w0n0 报警阈值重算。报警严格大于，等于不报。

`config()` 返回 study.py 的 analysis 注册信息，父级为 R01、G06、D09、Q09、D54。D54 的支持图签名、全部单删图、拟合签名与 20,256 行 effects.csv 由原代码重建并校验。另从 F 路径核对四角的逐图分派、同图分数、阈值和报警，比较共同统计字段。只复用同图 R01 的 LF 或 UB 实际读出。所有拆项用于机制诊断，不能按已见开发标签挑选支持身份。

## 输出字段

- `components.csv` 每产品、供体、W、N 一行。s0 和三层比 w8、w16、w24 及 original_w*；center、mad、threshold 均为 F 单位。parent_*_delta 始终相对 W0N0，same_w_*_delta 相对本 W 的 N0。正值表示增加。*_in_mad 均除以该产品 W0N0 的原始 MAD(F_support)，不再除 1.4826。阈值差等于中心差加 1.255×1.4826 倍的 MAD 差。
- `effects.csv` 每产品、供体、size、mode 一行。口径沿 D54，changed 为相对 q0w0n0 的分流变化。threshold 和 parent_threshold 为校准的 LM 分数阈值，与组件表中的门阈不同。flips、rescued、lost、net 指相对原父的报警翻转、改对、改错及净增报警。fixed_ 沿用原报警阈。threshold_only 为原报警阈不翻转而重校准后翻转，threshold_reversed 反向。正常图少报是改对。支持不计质量，calibration 和 combined 只供诊断。
- `interactions.csv` 按同产品、供体、size 记录门 gate、原报警阈 fixed、各自重校准 alarm 的同图变化。WN 固定 Q，以对应 q、w0、n0 为基准，左项改 W，右项改 N。center_mad 固定 Q、W，以对应 n0 为基准，左项改中心，右项改 MAD。fixed 的阈值仍统一用 q0w0n0 的报警线。changed、up、down 对这里的局部基准计算，不能一概当作相对 q0w0n0。
- 三个变化位按左项单改、右项单改、合改顺序，分类互斥。000 stable，101 left_only，011 right_only，111 either，001 joint_only，100 cancel_left，010 cancel_right，110 cancel_both。either 表示两项各自都足以复现合改变化。合改翻转量为 left_only、right_only、either 和 joint_only 之和。left_changed 和 right_changed 分别含被合改抵消的单项变化。
- `summary.csv` 按 kind、产品和库汇总。product=ALL 为本库，images 为原分母，donor_images 为逐供体重复后的事件分母，eligible 为可计入的供体数。effects 与 interactions 的事件计数按供体和图的组合累加。zero_* 是相应分母里计数为零的供体数。components 对签名方向计数、归一化变化的第 5、50、95 百分位按供体汇总。空分母不冒充零变化。size 包含 A、normal、anomaly、tiny、other、calibration 和 combined，后者是 A 与独立正常校准的并集，不作质量端点。
- `summary.json` 记录原父、四角见证、数值界限与各产品最小尺度。`audit.json` 记录输入凭据、清单与输出哈希。

输出预留 1 GB，CPU 目标 4 核，内存设计目标小于 4 GB。每产品独立估计各删除支持图，逐图向量化 Q 和 W，保留 16 条件的布尔分派及 D54 的紧凑核验量，不保留逐图参考矩阵。资源与运行时间未经实测。
