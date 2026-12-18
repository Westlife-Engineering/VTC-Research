# P40 输入接口

Tier 2 静态准备。输入来自 gpu41 的 [P26](../host_frontier/API.md)、[P17](../site_intervention/API.md)、[P19](../spatial_coverage/API.md) 和 [P34](../threshold_surface/API.md) 签收证据。原样本已用于此前各轮，这里复用同一批观察值。

## 列、产品、图组

`fc_inputs.ARMS` 依次为 P26 的 225 个宿主端点、P17 的 56 个位置替换端点和 P19 的 60 个空间覆盖端点。三个动作均可使用这 341 个端点。末尾另附原序 24 项 `REF`。其中 21 个参照同时也是宿主端点，两处分数按 FP64 位模式相等。DINO192、PC_MAP_1、PC_MAP_5 位于参照列。AP192 在两份名录中均保留。`ENDPOINT` 和 `CONTROL` 分别返回各区列号，`catalog()` 按矩阵列序给出来源、参数与角色。

`inputs().products[ds]` 按 P34 签收的产品序排列，每个产品按原分区行序拼接正常校准与正式测试。在三库中依次有 12、15 和 1 个产品。表中行数为本接口从签收文件核验的清单。

| 库 | 校准图 | 测试图 | 微小异常图 |
| --- | ---: | ---: | ---: |
| VisA | 6,932 | 2,162 | 722 |
| MVTec | 2,908 | 1,725 | 123 |
| KSDD2 | 1,668 | 1,004 | 8 |

`Product.scores` 为只读且 C 连续的 FP64 矩阵，形状为 `(n + len(y), 365)`。`n` 是校准行数，`y` 只含测试行，0 为正常，1 为微小异常，2 为其余异常。`name` 是产品名。`ids` 和 `groups` 是每行的完整样本和组标识。`indices` 保存校准和测试两段在各自全库原顺序中的行号。完整组键以 E006 `keyset` 对签收件校验，同时检查校准与测试之间的图和组隔离。

## 信号和评分参照

`Product.risk` 有三列，依次为 `MS0296`、`MS0297`、`MS0298`。`Product.cp` 为 `CP31`，均与 `scores` 的行对齐。`inputs().axes[signal]` 是原签收的右闭公共变点轴，分区原序列用键 `<signal>-<phase>-<dataset>` 取回。风险大于等于 t 时进入高档，再按 CP31 大于等于 u 选择 U，否则使用 B。未进入高档使用 L。`TRIPLES` 给出 P34 的八个 `(L,U,B)` 交叉见证，`h` 可访问既有 P34 模块。

`inputs().static[ds]` 按矩阵列序给出每个固定端点与对照的 13 维读数，末轴为 `STATIC_COUNTS + STATIC_RANK`。逐产品在第 `ceil(0.95n)` 个正常分取阈值，原分严格大于报警。`merge` 沿用 `rint(8*x)/8`。`READINGS` 按 P34 的三个报警口径、两组 AUROC 与两组 AP 排列，AP 变化最快。

| `inputs().references[ds]` | 形状与含义 |
| --- | --- |
| `alarm` | `(3, 2, 24)`，原分、归并严格、归并含等号，随后为微小检出和误报 |
| `auc`、`ap` | `(2, 24)`，原分和归并 |
| `iso` | `(24,)`，原分下同 5% 误报率的微小召回 |
| `omission` | `(产品数, 24, 3)`，删前每产品原分的微小检出、误报、AUROC |

`omission_margins(contributions, refs['omission'])` 对 VisA 或 MVTec 同时删除候选和对照的同一产品。`contributions` 的轴为候选、产品和六项原分指标，最后一轴依次是微小检出、误报、总检出、AUROC、AP、同 5% 误报率的插值微小检出张数。返回候选 × 所删产品 × 三项制度余量，正方向分别为多检、少报和 AUROC 增加。

`inputs().exact` 含 KSDD2 精确 AP 的公分母、秩权重和 24 对照的原分与归并分子。`exact.numerator(score, part.y, merged=True)` 可独立重算归并 AP 分子，使用同分组末端与整库所有异常。原分使用默认参数。

## 调用和复验

加载 E006 的 `runtime.sh`，进入 `$E6/extension/full_cube`，执行 `"$PY" -B test_fc_inputs.py`。同进程首次 `inputs()` 审核签收并缓存只读输入。新进程会重新校验签收。`protocol()` 返回 JSON 可序列化的证据路径、SHA-256、名录和加载实现摘要。路径相对于 `$R`。

```python
from fc_inputs import CONTROL, ENDPOINT, inputs, protocol

data = inputs()
part = data.products['KSDD2'][0]
assert (part.scores[:, ENDPOINT['AP192']] == part.scores[:, CONTROL['AP192']]).all()
raw = part.scores[part.n:, ENDPOINT['WC00']]
numerator = data.exact.numerator(raw, part.y)
signature = protocol()['sha256']
```

接口重算 P26 的 225 端点及 3 个外部压缩控制，与签收的 13 维静态读数核对。P17 和 P19 的新增端点逐库核对冻结阈值、产品读数与整库读数。24 个对照重新核对 P34 独立产品回放汇总。单测从六个 P34 签收块各取三点，逐库核对计数、排序、12 种读法、KSDD2 整数 AP 和主库单删最弱余量。
