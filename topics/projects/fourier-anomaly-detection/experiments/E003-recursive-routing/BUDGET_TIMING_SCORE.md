# STA07 变长输入的独立评分

Tier 2 静态实现。测试、评分和导表均为 `unverified`。代码见 [budget_timing_score.py](budget_timing_score.py) 和 [合成测试](test_budget_timing_score.py)。评分依赖已验收的完整质量父和一次同场交错计时，不读预热图分数，不读取复核池。

## 注册与导出

预先指定有序 `arms`、有向 `pairs` 和各臂完整质量来源 `quality`。由登记端写入两个配置。重复配对或未声明的来源会拒收。时延父只取已登记的 TA07 或其重试，决策为 `records/TA06.md`，预留 3,000,000,000 字节。

```python
import designs
import budget_timing_score as b

designs.write("STA07_design", b.design(arms, pairs))
designs.write("STA07", b.config("STA07", "TA07", quality, arms, pairs))
```

[study.py](study.py) 将 `study.json` 路径传给 `main`。生成 `summary.json`、`details.json`、`cases.jsonl`、`audit.json` 和 `cost.csv`。登记通过后 `export("STA07")` 调用 [tables.py](tables.py) 的标准导出器并附上按原字节复制和核对的成本表。逐例记录仅留执行端。

## 质量、预算与来源

完整质量按 2,381 张 A 与 9,840 张独立正常校准图逐图取实测分数。每图核对 ID、角色、图像签名、网格、优先序与选集、位置、首分与掩码证据。TA07 两轮逐行按图号和臂回查相同读出。所有新臂都必须独立读出。共同门、前缀与真实输入哈希的逐图跨运行复原由 R123 验收负责。这里复核 `active_sha` 格式、门判定、动作、真实预算与评分一致性。

| 质量来源 | 方法 | 原质量核对 |
| --- | --- | --- |
| R123 | Hnormal 固定 180，short 固定 72，H_short 在 H 取 72、L 取 192，L_short 反向，Lnormal 固定 84 | S109 |
| R94、R69 | r94_11、r69_mad | STA05 和 S109，后者用已验同分的 r69_mad 对照 r94_11 |
| R01 | Full、P61-160510、merger-only、AP192、A192、uniform、ag | STA05 和 S109 |
| R03、R40 | ag_random_16、r35_j_local | S13、STA03 |
| V00、V02 或其完整重试 | 可选的 resize616、resize532 | 仅为入场尺寸引入 SV00 或 SV02 |

保留 [paired.py](paired.py) 原样，以变长读取替代其定长预测入口。沿用 `quality` 与 `latency` 的种子 42、2,000 次重抽及分组方式。两个产品库分别核微小召回、总召回与正常误报。每个产品每臂的正常校准阈值为第 `n−floor(n/20)` 小值，严格大于才报警。独立从原分复算所有配对的本臂阈值与固定参照阈值点差、本臂阈值下同图救回与丢失。历史评分中同名或已证等价的臂逐项核质量、产品阈值和区间，方向一致的历史配对另核整行，含区间、固定阈值、得失与保护线。新配对由本轮重抽，审计表逐一记录实际存在的历史对照。

Full 和两个缩图对照的设计预算 0 表示整张网格分别进 576、484 或 361 行。缩图无 24×24 掩码命中定义，保留标准评分的空区间和零覆盖分母。跨尺寸时不能把空覆盖当成零命中率。ag_random_16 核查库和风险分布均为 16 张，牙刷产品取全库 12 张。质量可复用同图搜索，计时必须独立上传实际子库。

## 成本表和时延解释

主结果包含全部正式请求，混合池中每臂为两库各 100 图、每图正反两遍。对 TA07 已验签的 `summary.json` 按臂核混合 P50、最小最大耗时、观测数、显存峰值、常驻量和上传量。分库及混合 P50、P95 从两遍原始请求重算，核对分位数之比。历史时延不与本场合并。

`cost.csv` 按 `dataset`（MVTec、VisA、mixed）、`pool`（A、calibration、latency_A）、`arm`、`gate`（all、L、H）分组。三池有重叠，禁止相加。所有臂使用同图 r94_11 的门作分层。空层保持样本量零和统计值空缺。

- `n`、`groups`、`low`、`high` 按图和来源组计数。分支间可能共享来源组。`distribution` 逐项写为“实际视觉行数 x 图数”。`k_avg` 是平均视觉行数，`lm_rows_avg` 再加 37 个非视觉行。对 S109 共有方法和等价锚点核三池整体预算分布、门人数与 LM 输入均值。
- 仅实际时间池有耗时。每图每遍各计一次，`observations` 单列请求量。`p50_ms`、`p95_ms` 与相应 `ref_` 列给出本层及同层 r94_11 分位数，`p50_ratio`、`p95_ratio` 为两者相除。`paired_mean_ms` 和 `paired_median_ms` 是同图同遍本臂减 r94_11 的差值统计，`paired_faster` 为严格更快的请求数。
- 分层结果描述预算和实测耗时的共变。图像难度、产品、动作与预算可能共同变化，不能据此推断分支选择的因果效应，也不能用视觉行数替代实测加速。
