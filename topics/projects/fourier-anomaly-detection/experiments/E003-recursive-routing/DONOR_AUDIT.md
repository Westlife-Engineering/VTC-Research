# D23h · 交换供受图与分桶干预强度

[R23](records/R23.md) 保持产品、角色和父分支内的选集多重集。A 中的正常图可能使用异常图提供的格号，校准图则只能使用正常图的格号。因此换图后误报升高可能同时受具体图像的空间对应、供体选集形态和校准分布变化影响。D23h 在配对锁定后区分这些现象。结果为事后描述，不能把供体类别当随机处理，也不能据此改供体或重选随机种子。

## 入口与证据

`study.py` 调用 [donor_audit.py](donor_audit.py) 并传入当次 `study.json`。配置取 `name=D23h`、`kind=analysis`，`parents` 依次是 S23、D23、R19、R23、R01，`pred` 依次是 R19、R23，`samples` 是 A、calibration。需要 study 公共代码及 `swap_plan.py`、`paired.py`、`tables.py`。读出均已完成，程序无新前向。输出在当次运行的 `out/`。

1. 通过 `study.info` 校验五项登记、票据、清单与预测散列。核对 S23 的预测父级、R23 的 D23 票据及 R01 输入，重算已冻结 `assignment.json` 的摘要。每个 ID 和臂须唯一且覆盖完整。
2. 以 R19 的 `c18_p_j` 作父臂。逐图核对图像散列、R01 提示签名、角色、192 个唯一格、Yes 减 No 分差与分支。先验证 D23、R19 的选格顺序和分派一致，再检查实际 R23 供体全排列、环长、产品、角色、分支、跨原组条件、互换与旋转顺序、各臂重合量。交换只用已锁定的视觉哈希映射。标签、报警与掩码均不参与映射。
3. 核验 R01 的 `review.json` 所指缓存索引散列、每图缓存完整散列和文件元数据。在 CPU 只取其中的 FP32 merger 距离向量 `a`，校验形状、数值范围及 R19 的 `merger_sha`。每图稳定升序分 24 桶，每桶 24 格。对 `r23_bin` 独立验证所选桶直方图及按选格步骤对应的桶号不变。
4. 按库、产品、臂将本次读入的正常校准分差从低到高排序，取第 n−⌊n/20⌋ 小值，逐项核对 S23 的阈值点估计。报警一律用严格大于。汇总 A 时，逐库逐干预核对微小召回、全异常召回及正常误报的固定父阈差、重校点差和重校救丢人数，共 24 个端点。四项干预始终相对同一父臂，不加入二次重抽。

## 输出和分母

`donors.csv` 只列 `r23_swap`。按库、产品、接收图角色、父分支、接收图尺度、供体尺度、环长分组。尺度取 normal、tiny、other，全异常须合并后两项。校准单列 normal。环长 1 表示自供体，2 表示两图交换，3 表示三图循环。每行按接收图计数，`images` 是分母，`nonself` 是真实换图数。更换供体可能仍得到同一选集。

`bins.csv` 按上述前五项和干预臂分组，分别列交换、旋转、桶内置换和全格盲置换。两表均只列实际存在的组合。除分组键外所有列均为可加总量，按所需分层求和再取比例。表中的校准统计描述定阈样本自身，不能充当 A 的独立误报率。

| 两表共有项 | 解释 |
|---|---|
| `reference_alarm`、`fixed_alarm`、`alarm` | 父分数过父阈、干预分数过父阈、干预分数过自身阈的图数 |
| `fixed_rescued/lost`、`recal_rescued/lost` | 两套干预报警分别对父报警的救回与丢失。异常由漏到报、正常由报到不报为救回。召回差用救减丢，误报差用丢减救 |
| `threshold_change` | 干预分数固定时，仅切换报警线就改变判定的图数 |
| `covered_images`、`ref_any/any_hit`、`ref_all/all_hit` | 有缺陷格的图数，及父臂和干预臂命中至少一格、命中全部格的图数。无缺陷格时覆盖率留缺 |
| `rows/shared/displaced` | 总保留行数、与父集合重合行数及移出行数，后两项相加等于第一项 |
| `changed_set/first_kept/first_unchanged` | 选集变化、原首格仍入选、首个优先格仍相同的图数。语言模型仍按原空间序接收所选行 |

`bins.csv` 另列以下量。

- `full_bin_rows` 为原臂选满的桶内行数，桶内置换无法将其挤出集合。`partial_bin_rows` 为其他已选行数。若某桶原选 c 格，可移出至多 min(c,24−c) 格。各桶求和为 `bin_max_displaced`。父与桶内均匀置换的理论期望重合量是 Σc²/24，`bin_overlap_numerator` 存 Σc²，汇总后除以 24。三项均针对父集合，只有桶内臂受此容量限制。
- `band_count_delta` 是父与干预所选桶直方图绝对差之和的一半，按图求再相加。分桶臂必须为零。
- `peak_in_parent/peak_in_arm/peak_retained` 分别计全图 merger 距离最大格被父臂、干预臂、两者同时选中的图数。同分取原格号最小者。原峰保留率以 `peak_in_parent` 作分母。
- `ref_max_a/max_a` 和 `ref_mean_a/mean_a` 分别累计两臂逐图已选格的最大和平均距离，除以 `images` 得图均值。`max_a_preserved` 为已选最大距离值不变的图数。峰值相等未必保住同一位置。桶匹配仍可能改变桶内峰值和邻域。

`summary.json` 保留父票据、样本和缓存索引散列、交换表摘要、五臂各产品阈值、核对数量、两表散列及按库×角色×尺度×干预汇总的分桶表。汇总不同干预时不得将同一图重复计作独立图。不设新过线标准，供体相关性与抽样敏感性另见 [L23](SWAP_BLOCKS.md)。

## 合成核验范围

[test_donor_audit.py](test_donor_audit.py) 使用内存构造的图号、桶、同分阈值和报警。覆盖标签改变不重配、同组冲突、满桶、同桶数但步序错配、固定与重校方向、S23 交叉核对。正式计时期间禁止执行。当前未运行（unverified）。

```bash
source env.sh
taskset -c 52-55 "$PY" -B - <<'PY'
import control, unittest
with control.lock("timing", shared=True):
    suite = unittest.defaultTestLoader.loadTestsFromName("test_donor_audit")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
PY
```
