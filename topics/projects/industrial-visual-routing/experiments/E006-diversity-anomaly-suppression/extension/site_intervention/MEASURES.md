# P17 机制表与逐图复核

机制计算只读取三库正式测试和正常参考留一的已签收证据。每个测试产品取自己的正常留一及校准阈值。原始 AP192 回答以原 E006 签收分数矩阵、逐图原始输出及行序为准。正常留一的 AP192 回答由 P1 签收矩阵和对应的原始行核对，连接键为 `dataset/category/held`。检查留出身份、余库顺序、模板、来源、选序及 Yes−No 分。风险以 P4 签收校准所绑定的预计算封存为准，逐产品使用第 8、16、24 层逐层峰值的 `z >= 2`。此处的风险分与 P17 的同格热点信号有各自的定义。

## 接口

从 E006 目录载入 [runtime.sh](../../runtime.sh)，在本目录调用机制模块。

```bash
source runtime.sh
"$PY" -B "$E6/extension/site_intervention/test_site_mechanism.py" -v
cd "$E6/extension/site_intervention"
"$PY" -B - <<'PY'
from site_plan import check
from site_mechanism import response_matrices, tables

stamp = check()
surface = response_matrices('KSDD2', stamp, category='surface')
result = tables('KSDD2', stamp)
PY
```

第一条 Python 命令执行 CPU 合成单测。两条读取正式数据的调用依赖 P17 正常及相应测试签收。

`response_matrices(ds, stamp, category=None)` 保留测试签收行序。指定产品时沿原行序筛选。所有二维矩阵都按 56 个 `arms` 排列。可按 `ids`、`group_ids`、`category`、`truth`、`high` 和 `risk_z` 定位逐图观察与配对。原始分和冻结阈值分别为 `score`、`cutoff`，对应 AP192 一维列为 `ap192_score`、`ap192_cutoff`。原始差 `raw_delta` 为当臂分减 AP192 分。`normal_adjusted_delta` 从原始差扣去同产品正常留一的逐图配对均差。`cutoff_adjusted_delta` 从原始差扣去同产品当臂阈值减 AP192 阈值。`alarm` 和 `ap192_alarm` 分别按各自冻结阈值取严格大于。三类差共享行列，可以用同一图的两臂直接作差。

`tables(ds, stamp)` 接受每次一个库，返回以下标量记录列表。每条记录含 `dataset`。

| 表 | 口径 |
| --- | --- |
| `site_geometry` | 每图原 AP192 与当臂 AP 原分总量、移除与补入 AP 原分总量及格均值、移除减补入的 AP 原分。以 FP32 原图分提升到 FP64 求和。配对臂有匹配对数、绝对 AP 差与绝对 AP 名次距离的对均值和最大值。热点使用全图三层同格信号前 1、3、6、12、24、48、96 格，给累计入选格数、AP192 基线数及总可能数。 |
| `site_response` | 三类逐图差的图均值、中位数及正负个数。给严格报警计数、率、相对 AP192 的报警开启与关闭。 |
| `site_same_set` | 按当臂给出有同集的图数及配对数，区分 SITE 臂与原比较端点，并单列 AP192。同一集合的原始读出必须相同，同集的报警分歧按两臂各自冻结阈值计算。SITE 配对按左臂计数，汇总两臂时同一对会出现两次。 |
| `site_micro_coverage` | 微小异常图的掩码格原始面积总量、入选面积和图均覆盖比例。给覆盖从零到非零、从非零到零、覆盖比例增减及相同的图数。覆盖比例差绝对值不超过 `1e-10` 计相同。给 AP192 与当臂检出、救回和丢失，并把救回和丢失分别与覆盖增减或相同交叉。 |
| `site_normal_reference` | 每产品留一图数、AP192 原始均分、当臂均分、配对均差及其总体标准差。 |
| `site_ksdd2_witness` | 复核 P15e 的逐图真值、风险、基线 AP192 分、非微小异常的等分中秩和实测风险掩码。输出产品内零基 557 和 958 的原图身份、风险、组键、图像哈希、基线分和上半档分母。 |
| `site_ksdd2_influence` | 在 KSDD2 原样本、各删一图与同时删两图的四种样本上，用同一批原分重算 Average Precision 和 AUROC。保留两类分母、删除身份、同样本的相对 AP192 差和相对未删图变化。报警计数沿用原阈值。 |
| `site_mechanism_sources` | 相对于 `$R` 的来源路径及 SHA-256。接收、校准与门控签收件进一步定位矩阵、原始逐图索引和 P15e 复核证据。 |

前三张分析表同时保留每产品和库内 `ALL` 的图级汇总，交叉风险 `all, low, high` 与真值 `all, normal, micro, other`。`ALL` 的均值按图汇总。微小覆盖表有相同的产品和风险轴。各格 `images` 是图分母。计数在空格为 0，均值、比率、最大值与中位数在分母为 0 时留空。配对误差只在 `placebo` 臂有匹配对。两张删图诊断表仅在 KSDD2 返回。删图分析采用历史复核指定的两张异常图，属于事后影响诊断。

## 计算依赖

- [site_mechanism.py](site_mechanism.py) 用 NumPy 计算配对分差、面积和平均精度。并列分在同一个精度更新点。AUROC 复用原 [mechanism6.py](../../mechanism6.py) 的 `auroc_rows`，给同分正负对半分。sklearn 仅用于独立核验。
- [site_routes.py](site_routes.py) 固定 56 列、热点前缀和原 AP 稳定选序。[site_accept.py](site_accept.py) 与 [site_plan.py](site_plan.py) 提供签收接口、行序和实验指纹。[site_session.py](site_session.py) 提供同集回答字段、原图身份和正常留一成员定义。
- [stage6.py](../../stage6.py) 读取原 E006 签收矩阵及逐图索引，[contract6.py](../../contract6.py) 按签收校验原始行并解包原始地图，[common6.py](../../common6.py) 提供身份摘要及运行定位，[statistics6.py](../../statistics6.py) 验证冻结校准。[response_audit.py](../adaptive/response_audit.py) 和 [response_plan.py](../adaptive/response_plan.py) 固定 P1 留一 AP192 分数行列。
- P4 高低风险来自 [grid.py](../conditional/grid.py)、[prepare.py](../conditional/prepare.py) 和 [risk.py](../severity/risk.py) 对应的签收数组。KSDD2 的两张见证图查验 [P15e 行表和掩码](../rank_match/IMPLEMENTATION.md)，并按 [P15e 复核](../REVIEW.md) 限定删除范围。

## CPU 验证及范围

合成用例检查 56 列对齐、三种响应差、独立阈值、配对误差、真实面积口径、同集回答与报警、空格、并列排行及删图。

`local-measurement`。2026-12-18 北京时间，gpu41 的 28 项 P17 CPU 单测通过，其中机制 9 项。额外用 sklearn 1.5.2 核对 57 列含同分的合成 AP 和 AUROC，绝对误差限为 `1e-15`。只读核对三库全部 4,891 个原 AP192 逐图回答、选序和对应的 P4 风险封存、KSDD2 的 P15e 实测掩码及两行身份、P1 全部 876 个正常留一原始回答。日志及退出码位于 `$R/extension/site_intervention/measures-cpu-02.{log,rc}`。正式 P17 机制结果需待对应签收后复验。
