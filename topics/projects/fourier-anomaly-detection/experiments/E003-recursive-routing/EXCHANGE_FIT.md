# R38 · 分开检验查询检索、支持拟合和高侧动作

[实现](exchange_fit.py)由 `study.py` 以 G38 CPU 重放调用。[合成测试](test_exchange_fit.py)在编写时未执行，测试与正式重放均为 `unverified`。运行配置、预登记、计分和后处理由外层记录。

## 两个检索与拟合交叉

`arm(query, fit, high="ub")` 的第一项选择查询时实际用的中层库，第二项选择同产品正常支持上拟合的整套统计。下列两个表均固定四场去均值门、LF/UB、原 merger 与 192 行预算。表的行是查询检索，列是支持拟合。

|查询库|full 拟合|typical 拟合|
|---|---|---|
|full|e17_p_no_mean|r38_qfull_ftypical|
|typical|r38_qtypical_ffull|r22_typical_no_mean|

|查询库|whole 拟合|typical 拟合|
|---|---|---|
|whole|r22_whole_no_mean|r38_qwhole_ftypical|
|typical|r38_qtypical_fwhole|r22_typical_no_mean|

横向比较固定查询图谱，交换四层的位置与尺度统计以及去均值首门自身的 MAD 统计。纵向比较保持整套拟合固定，只换中层距离。各列的正常支持都按 [R22](records/R22.md) 在同一批正常图上整图留一。full 沿用 D09 与原正常库，whole 和 typical 使用 Q22 实测支持距离。交叉臂不会用查询库重新调整另一套拟合。去均值门保留原两峰混合、尺度转换与高侧闭阈值。门的拟合不涉及下游每产品报警阈值。

两个对角在 G17、G22 已有证据，typical 对角在两组共享。仅新增四个交叉。若交换后分派或报警崩溃，首先考虑查询与支持尺度失配，不能直接推出某种查询库不能检出缺陷。whole 与 typical 虽同为原中层行数的四分之一，前者留一后各支持图的可见行数不同，仍存在参考覆盖与支持分布的混杂。

## 高侧动作

固定 G22 的 whole、cycle、typical、extreme 四种匹配检索与拟合，分别生成 `r38_{mode}_j`。强制逐图与对应 `r22_{mode}_no_mean` 的门输入、分数和分支相同。高侧从 UB 改用 R12 的 J，低侧仍用 R01 的 LF。全库 LF/J 对照为 G18 的 `c18_p_j`，全库 LF/UB 对照为 G17 的 `e17_p_no_mean`。这组检查能区分动作影响与门分派变化。下游正常报警线可能随动作重校准，须另看固定阈与重校准归因。

## 证据约束

- `PRED` 使用 R01、G06、R12、G11、G15、G17、G18、G22。`PARENTS` 再含 D09、Q09、D22、Q22。仅读取 support、A 与 calibration。用 G15 的注册校验和 `dual_memory.align` 按 ID 对齐不同分片顺序，拒绝缺失、重复和角色漂移。
- 核对 Q22 冻结的 D22 选行位置文件及回执。用 `row_verify.check_row` 逐图检查 Q09/Q22 共同输入、视觉与提示签名、支持序号、行数和 merger 摘要。用 Q09 最大相似度重建原四场，与 R01 验签。查询 whole 对 Q09 的独立整图子集重算允许沿用 R22 的 1e−5 绝对误差，merger 必须相同。实际输入始终取 Q22 的物理检索值。
- `layer_drop.prepare` 复核正常库及 D09 全库留一。`row_gate.prepare` 重算 G22 所有拟合并逐项核对其原报告。报告内的 `check` 是 D09 独立 whole 路径，只供核查。逐图复算原 P61、merger、G17、G18 以及 G22 的 PKB 和去均值预测，核验位置、掩码、顺序、动作、门分数、首分和读出来源。
- `decisions` 仅读四场与支持拟合。标签和旧预测只用于验签或汇总。预测复制实际动作的完整 `binary_inputs.SOURCE`。J 若复用了 R01 已有读出，仍记 R12 的动作来源。没有新模型前向、时延或端到端节省证据。

## 输出

`SPECS` 将新臂名映射为查询模式、拟合模式和高动作，`ARMS` 是八条新臂。`CODE` 需外层补入登记脚本。所有文件在 G38 的 `out/`。

- `predictions.jsonl` 记录 `query_mode`、`fit_mode`、`maps_sha`、`signals.gate_value`、全库同动作母臂 `parent_arm`、`parent_branch`、实际分派和选格读出来源。
- `dispatch.csv` 按 dataset、product、role、size、arm、parent 汇总，`to_high` 和 `to_low` 均以该行 parent 为原分派。交叉臂对全库母臂、同查询库对角、同拟合库对角分别计数，重复参照去重。J 臂分别对全库 J 和对应 G22 对角，后者门翻转应为零。每对各自覆盖全部查询，禁止跨 parent 累加作独立图数。calibration 的 size 沿用 normal，按 role 单列。
- `fits.json` 复存与已核 G22 相同的各产品正常统计和留一场摘要。按 `fit_mode` 索引 `models`，无需重新拟合交叉臂。
- `summary.json` 保存各臂规格、参照、分派、验算次数及 whole 查询复核的差异元素数和最大绝对差。`audit.json` 记录父回执、清单及其他输出哈希。
