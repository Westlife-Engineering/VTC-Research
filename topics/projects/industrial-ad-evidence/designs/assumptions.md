# E001 设定审查 · 192 行之外还沿用了什么

2026-12-27 · Tier 1–2。[修订后的计划](../experiments/E001-budgeted-evidence/PLAN.md) · [比较口径](../experiments/E001-budgeted-evidence/README.md) · [四个研究问题](../IDEAS.md)

**最重要的改动是把总计算量交给策略决定。** 旧稿允许改变策略，却把固定预算写进了总问题。固定行数有助于隔离布局、内容和读出，在新方案中作为局部对照。以下历史证据均为原协议下的 local-measurement 或原计划记录，修订判断为 workspace-inference。无本项目实测。相对链接可从本地基线 `97e377afaa98635fcd0a0c9694c2cdb6bda0baeb` 追溯。

## 先辨认已经测过的弹性

| 选择方式 | 回答的问题 | 前序证据 |
|---|---|---|
| 固定 K，逐图换选法 | 同样多的行应该挑哪些 | [Fourier E003 登记版](../../fourier-anomaly-detection/experiments/E003-recursive-routing/PLAN.md#L44-L47)的主档为 192/576。这个口径适合研究选点。 |
| 固定比例 r，K 随完整网格 N 变化 | 增加输入规模后，相同保留比例表现怎样 | [工业质检预算表](../../efficient-industrial-vtc/experiments/README.md#视觉预算)保留 1/3、1/8 两档，取消原分辨率一律 192 行。[原图六档](../../industrial-visual-routing/experiments/E008-native-compression-ratios/results/REPORT.md#L18-L27)中 VisA 的 P61 比自家同档微小检出最高的固定动作多检 27 张（1/3）与 8 张（1/12），后者区间含零。 |
| 同产品同 N，按内容或已有证据决定花多少 | 多给这件工件的计算，能否用在更有价值的地方 | 新 E001 要直接测的部分。历史多档曲线只提供候选动作。按图分配要与同平均成本的固定策略和保持预算分布的错配策略比较。 |

## 另有八处需要改动

| 旧稿的问题 | 为什么影响结论 | 现在怎么处理 |
|---|---|---|
| 1. 只训练等量交换 | 同图同 K 的两个分配一起加上任意偏移，交换标签相同，最优 K 却可能改变。 | [学习两种价值](../IDEAS.md#4-把压缩目标换成缺陷可辨别性)。用交换学花在哪里，用同图增减一组或一阶段学是否值得继续。 |
| 2. 搜索或验证都默认花完最后一组 | [Fourier E002](../../fourier-anomaly-detection/experiments/E002-signal-localization/REPORT.md#L5-L7) 的白化在固定双窗下提高覆盖，按需时 383 张微小图只开 22 张。选哪里和何时开是不同能力。 | 加入立即判断、继续搜索、正常参照、按需复查。分开看正常和异常谁能安全早停。 |
| 3. 用一个输入大小和固定配额代表所有尺度 | [原图 E007](../../industrial-visual-routing/experiments/E007-native-resolution-routing/results/REPORT.md#L11-L15)照搬 CP31 集中度统计的前 48 和前 192 格，VisA 七条路由的 AUROC 和 AP 均降。[配置表](../../industrial-visual-routing/experiments/E007-native-resolution-routing/configs/mapping.md#L11-L17)显示实际输出仍为 round(N/3)，原图固定输出 192 未跑。 | 672² 和 144+24+24 用于起步示例。预算比例、输入分辨率、疑点的实物范围各自可变。变尺度可加同网格先缩后放的对照。 |
| 4. 完整过塔再选点成为唯一写清的执行路径 | [7B 短答计时](../../efficient-industrial-vtc/FINDINGS.md#L7-L20)中，缩图保留 361 行，P50 仍低于八个保留 72 行的方案。只省语言输入可能错过主要开销。 | 早期就测可省空间，允许在编码前选采样尺度、塔内读出、跳过后段或渐进追加。明确每个动作决策时能见到什么，计入已付成本。 |
| 5. 用 392² 近行数缩图承担效率比较 | [原计划的等时对照](../../efficient-industrial-vtc/experiments/E001-lightweight-routing/PLAN.md#L23-L27)比较同样等待时间能看多少。相近 K 不保证相近成本，少量昂贵回退还会被中位数隐藏。 | 恢复同机等时缩图与固定策略。报算术平均、总耗时和 P95。相同预算分布也复测实际时间。 |
| 6. 布局干预漏掉长度与报警漂移 | [Real-IAD 原复核](../../efficient-industrial-vtc/experiments/E002-defect-context/results/review-binary-shift/binary-shift.md#L7-L13)同一固定阈值，S0 从 192 到 72 行，检出 32→47，误报 12→23，两边各 96 件。长度、内容和读出都在变。 | 加预算单独判分、保留 K 改均匀选点、错配 K、固定模板变长。整策略校准。[分辨率口径](../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/PLAN.md#L90)和[路由口径](../../fourier-anomaly-detection/experiments/E003-recursive-routing/PLAN.md#L47)在 n=32 时取第 32、31 小，单列实际误报。 |
| 7. 视觉和学习对照偏弱 | [读层诊断](../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/DIAGNOSTICS.md#L20-L37)中，第 16 块和 merger 的 M 档像素 AP 为 18.86% 和 6.75%，实际误报也不同。[旧 S0](../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/REPORT.md#L5-L31)已测逐格、局部和全局头，验证损失较早触底。 | 抽查中间层、聚合和参考尺度。3B 重建同容量的位置监督头，对照学习增量价值，保留验证最佳和末段。历史 7B 排名留在原条件下。 |
| 8. 直接复用开发产品清单 | [P0](../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md#L28-L33)含 mint。[扩展分组源表](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/results/transfer/classes.csv.gz)筛选 fold=A、db=real 后 12 类含 usb。两者都在[工业质检六类留出](../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md#L21)中。 | 本批按保留既有封存组的承诺剔除冲突类。usb_adaptor 与 usb 是不同产品。先核 bottle_cap 和 usb_adaptor 的工件级交叉，其他产品也按角色表核查。跨项目重名不等于已发生训练泄漏。 |

## 哪些设置保留

3B、FP16、单图首分适合 gpu39 先做低成本 AD 实验。真实微小检出、全异常检出、误报和实耗用于判断实用价值。固定 K 的位置反事实、同底图合成干预都可继续。旧数据集只提供开发起点，[历史暴露](../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md#历史暴露)单列。上述检查按研究问题选用，不要求每项尝试跑完整张表。
