# P15e 计算与复验

先从 E006 目录初始化 [runtime.sh](../../runtime.sh)。编译产物沿用 P15d 签收的 `$R/extension/ap_expectation/expected_ap.so`。以下命令依赖现有的 `$R/expert/isolated`。

```bash
source ./runtime.sh
cd "$E6/extension/rank_match"
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"

"$PY" -B ../operations/control.py run position.py static
"$PY" -B ../operations/control.py run position.py seal
"$PY" -B ../operations/control.py run position.py run --workers 8
"$PY" -B ../operations/control.py run position.py run --workers 8 --verify
```

`static` 先跑 7 个 CPU mock，再校验全 28 产品的分档和重复源锁定，并在实际、序号 2,048 和 4,095 三组原 P15c 分配上重算两方向的三种积分 AP。它可以单独读取已有证据。样例穷举所有端点联合选择，再用 sklearn 算阈值 AP。另用两个 worker 从合成数据核对完整结果数组。正式运行逐次独立重算 1 档对照的两方向积分和差值，并和 P15d 原数组比较，绝对误差限为 `1e-12`。

封存件 `$R/extension/rank_match/protocol.json` 固定 [方案](PLAN.md)、实现和测试、执行入口、授权、P15b/c/d 与 P15 封存件、共享库、逐库签收件、数组轴、随机种子和运行版本。加载时检查 P15b 行键、P15/P15d 的来源链与使用文件的摘要。各库运行指针为 `$R/control/rank-match-{KSDD2,VisA,MVTec}-id`。复验使用同一登记目录，重算后核对逐文件字节摘要。并行工作以连续区间计。同一产品内完全相同的掩码共享一次积分。

## 分区和可交换性

每个产品×真值类按 AP192 历史原答 FP64 值从低到高排序。对占据半开零基位置 `[lo, hi)` 的同分块，1、2、4、8 档使用整数下取整 `B*(lo+hi)/(2*n)`。精确档使用升序同分块编号。行表的 `midrank` 为一基中秩 `(lo+hi+1)/2`。该秩包含重复源。生成掩码时，每个在同一库测试集中出现多次的 `group_id` 下全部行固定在原分档。每个其余分区恒定高低档人数。1 档整列读取 P15c 三类掩码。其余级别沿用 P15c 分区内均匀排列，以 NumPy 运行版本固定的 PCG64 序列生成，种子元素为 `[42,15,5, 级别索引, 库索引, 库内产品排序索引]`。

`eligible` 计入分区内的单例源。只有单例源里同时出现原高档和原低档时，这些行才计入 `exchangeable`。一个分区有 `h` 个原高档单例、`l` 个原低档单例时，期望换档行数为 `2*h*l/(h+l)`。该数分别计入高变低和低变高的行。空档、只有一个风险档和锁定行的期望换档数为零。交互的可交换行数只计入同一产品的两侧都可交换时的行。报告每库宏结果时，计数按行求和，AP 与各配对差按产品等权。

## 结果接口

每库运行目录的 `accepted.json` 记录文件摘要。下列数组保留全精度，分配轴第 0 项始终是实测，1 至 4,095 为重排。

| 文件 | 形状与含义 |
| --- | --- |
| `masks-{产品}.npy` | bool，`[5,4096,图像]`，双侧联合分配。结合 `rows.csv` 的真值可逐位恢复两个单侧分配。在重排侧取对应第 i 个分配，在另一侧取第 0 个分配。 |
| `ap-{产品或ALL}.npy` | FP64，`[5,4096,3,3,2]`，级别×分配×重排侧×响应×方向。重排侧为 `normal, anomaly, both`，响应为 `actual, removed, only`，方向为 `forward, reverse`。 |
| `delta-{产品或ALL}.npy` | FP64，`[5,4096,4,3]`，级别×分配×比较×响应。前三项为配对正向 AP 减反向 AP，第四项为双侧重排差减两个单侧重排差再加实测差。原交互严格为零。 |
| `center-{产品或ALL}.npy` | FP64，`[5,4,3]`，每个比较在实测及全部重排中的均值。 |
| `maximum-{产品或ALL}.npy` | FP64，`[4096]`，每个分配在 60 项比较中的最大绝对中心化差。 |
| `rows.csv` | 产品内行索引、行序摘要、原始 AP192 值、一基中秩、真值、风险、单例源和分区编号。 |
| `cells.csv` | 每个产品×真值×档的原高低档人数、锁定、可交换、期望及样本换档数。保留等频级别里的空档。 |
| `counts.csv` | 按正常、微小、其余异常、两类异常、总体聚合的分区数量与行数，以及预期和样本换档数。每库 `ALL` 为各产品的合计。 |
| `summary.csv` | 每个产品或库内宏的 60 项比较。报告实测、对照均值、差、对照分位数、单项和共同尾数分子与比例、联合半径和可交换行数。 |
| `results/summary.csv`、`results/counts.csv`、`results/receipts.csv` | 跨库拼接的轻量索引，库内宏标记为 `ALL`。 |

级别轴始终为 `1, 2, 4, 8, exact`。每项尾数用实测在单项或最大绝对偏差分布中的位置，含实测和相等值，数值相等容差为 `1e-12`。分位数只用重排，联合半径取含实测最大绝对偏差的 95% 上位分位数。精确同分层若缺少风险混合，比较值可恒等于实测，必须同时读可交换行数。不同级别的分配以相同序号组成共同尾数。级别 1 继承历史排列，其他级别按各自种子生成。共同尾数用于这一次固定回顾性比较。
