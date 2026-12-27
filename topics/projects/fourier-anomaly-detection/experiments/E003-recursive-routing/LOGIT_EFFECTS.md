# D91p 三种首位读出的报警复核

Tier 2 静态实现。按 [R91 预设](records/R91.md)，`logit_effects.config()` 登记父 R91、D91、D86，只分析 A 和独立正常校准，预留 100 MB。复查既有开发判断，不改变原协议、门、读出或晋级依据。这里没有执行模型、评分或测试。

## 来源和数值

1. 经 study.info 和 study.path_for 核验父收据、清单、程序、D91 输入索引和数据文件。R91 的 logits.jsonl 由 review 中的 files_hash 经 audit_files.json、各分片 done.json 追溯到文件哈希。逐图回读 D91 并调用 raw_verify.check_record，核图像与缓存身份、提示、选集、压缩位置、读出、双 BF16 格式和组内臂。覆盖每图 28 臂，以 D91 保存的原始分支分层。
2. original 是原 FP32 log_softmax 两项分别提升到 Python 浮点后相减。snap 复用 D86 约定，将 original 乘 65536 后取最近偶数，再除 65536。raw 是 R91 真正观测到的两项 BF16 值分别提升至 Python 浮点后相减。每个唯一 LM 输入和每个图臂实例分开核对。共享一次前向的臂不构成独立观测。
3. 每个产品和臂的三种分数各自对完整校准组重新排序，第 ceil(19n/20) 个值为阈，严格大于才报警。同分计数包含被选作阈值的校准样本。只对单调的 snap 检验阈值与报警不增的性质。raw 的排序、同分、阈值和报警允许与其余两种都不同。
4. 以原始记录重建 D86 五张 CSV 的原文本格式和 SHA-256，连同样本、来源、覆盖数和既有评分核验项数检查 D86 摘要。另用当前实现对齐每个产品及分支的 original、snap 计数、每个阈值、P61 点差、守门判断及删一列表。D86 表中的 raw_failures 指原协议删一未过线列表，本模块相应字段名为 original_omission_failures。

## 结果文件

- `thresholds.csv` 给出产品、臂、校准分母、阈位以及各模式独立阈值、同分数和严格超过的图数。raw_ne_snap 在本表指两种阈值不等。
- `pooled.csv`、`products.csv` 分库、逐产品报告 A 和校准，按原分支与尺度分组。星号是整库或全分支。size=all 覆盖该角色全部图。n 为图数，alarm 为报警数，equal 为同阈值图数，near 与 below 分别为严格在线上、线下且间距至多 2⁻¹⁶ 的图数。除以本行 n 得相应比例。up/down 是对应同图报警 0→1/1→0。raw_ne_snap 等字段在这两表统计分数不等的图数。校准的报警与同分只反映拟合内分布。
- `paired.csv`、`paired_products.csv` 为 A 逐库、逐产品各臂相对 P61-160510 的微小检出、全异常检出、正常误报。分子见 alarm 与 ref_alarm，分母为 n。diff 和 pp 在分库表表示候选减参考的报警张数差和百分点差。检出差至少 −2 点、误报差至多 +1 点，直接按整数交叉相乘判定。omission_failures 按库内所有产品依次删一，包含该端点支持数为零的产品。逐产品表省略无分母项。微小是全异常子集。
- `gates.csv` 每臂按两库共六项汇总。passed 要求原样本六项均守线，omission_stable 额外要求每个删一判断也过线。此处仅复算 D86 点差，无新重抽、置信区间或独立测试推断。
- `high.csv` 对 r27_zero、r46_raw_only、r74_random、r74_vote 和 R79 六臂核 c18_p_j 分支一致。H 侧要求实际输入同一组，三种读出逐图相同。只在此条件下把同一模式的报警差定位到不同产品阈值。按产品、库、角色、端点出表，校准只有正常项。
- 两类配对表和高侧表中 rescued/lost 表示错误纠正或新增错误，正常样本以不报警为正确。kept_rescued、kept_lost 要求与 original 在同一图保留同方向变化。new_rescued、new_lost 是该模式下新增的同方向变化，包括方向反转。仅比较净差可能掩盖这种替换。
- `cases.csv` 保存全部 raw 与 snap 分数不等、任一模式报警位变化，或 A 的 original 严格线上小间距图臂。calls 按 original、snap、raw 顺序作为三字符读取，保留前导零。阈值按库、产品、臂回查 thresholds。定位原始证据时，shard 对应 audit.json 中 logits.shards 的键，line 为分片从 1 开始的行号，group 为该行从 1 开始的组序号。原双 log_softmax、原始双 logit 和压缩位置均在对应记录中。个案只留执行端。
- `summary.json` 的 unique_counts 复核 R91 唯一输入上的不等数和总图臂数。arm_rows 为按角色展开的图臂统计。raw_snap 前缀直接比较实测与离散化，guard_changes 与 six_changes 均以 original 为基准。`audit.json` 保存父收据、分片位置与输出指纹。

## 合成核验

`python -B -m unittest test_logit_effects` 为 **unverified**。测试覆盖独立重排、共同与不同阈值、正负小间距、双向报警、相同 H 输入、跨读出保留与反转、稀疏产品删一及 D86 表格格式。
