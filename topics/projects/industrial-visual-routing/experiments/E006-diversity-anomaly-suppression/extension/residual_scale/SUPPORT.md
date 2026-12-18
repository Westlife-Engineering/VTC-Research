# P25 选集、排名与回答支持分析

[rs_support.py](rs_support.py) 从 P25 生产签收读取 71 个新增端点、15 个原 λ 见证及 AP192 参考。它按 17,906 张图的原分区分别运行。KSDD2 开发集 631 图包含原样继承的 16 张 smoke 图。正常支持使用三库 876 张参考图的整图留一回执。正式校准和测试按库单独读取，样本数与分区见 [RUNNER.md](RUNNER.md)。同一张图的两个端点用原始格 ID 和原回答配对。

## CPU 入口

在 E006 的实验目录加载 `runtime.sh`。长命令放在 gpu41 的独立 tmux 会话，分析日志写入各自的 `/tmp` 文件。下列命令使用现行运营入口。

```bash
source ./runtime.sh
export RS="$E6/extension/residual_scale"
export PYTHONPATH="$E6/extension:$RS:$PYTHONPATH"
cd "$RS"

"$PY" -B -u -m unittest -v test_rs_support

phase=dev
dataset=KSDD2
log=$(mktemp "/tmp/p25-support-${phase}-${dataset}.XXXXXX.log")
"$PY" -B -u ../operations/control.py run "$RS/rs_support.py" "$phase" "$dataset" > "$log" 2>&1

log=$(mktemp "/tmp/p25-support-verify-${phase}-${dataset}.XXXXXX.log")
"$PY" -B -u ../operations/control.py run "$RS/rs_support.py" "$phase" "$dataset" --verify > "$log" 2>&1
```

| 阶段参数 | 输入门槛 |
| --- | --- |
| `dev KSDD2` | P25 smoke 和 dev 签收。核对 smoke 的原始行回执、元数据和分数矩阵在 dev 中原样保留。 |
| `normal all` | P25 normal 签收。按 `dataset/category/held` 与 P1、P5、P16 对齐，使用原 P1 AP192 留一答复。 |
| `cal VisA`、`cal MVTec`、`cal KSDD2` | 对应 P25 校准签收。按产品重算签收阈值，见证沿用原 E006/F155 签收答复。 |
| `test VisA`、`test MVTec`、`test KSDD2` | 对应 P25 测试和同库校准签收。校准与测试核对 ID、组 ID、文件哈希、像素哈希的隔离和产品集合。 |

正式命令待对应 P25 签收后运行验证。分析沿用生产签收完成的 GPU 几何复放，逐图检查签收索引定位、原始回执 SHA-256、样本归属和原读出绑定，逐一核对原见证的选序、选集和回答摘要。各阶段可独立出表。测试读取已签收的同库校准来源。每张图的集合和答案摘要来自一次实际 B1 回答，开发集和整图留一均使用原始分差。

## 比较口径

比较方向一律左臂减右臂。相邻档共 170 个有向比较，沿五种状态从共用 `RS000` 起步。前五条无向边中有四条同时改变抑制状态。其余比较为减 AP192（86）、减同状态 λ=4（81，零点对关闭抑制的 λ=4）、启用抑制减同 λ 关闭抑制（68）、非零端点减共用零点（85）。按 [STATIC.md](STATIC.md) 的定义复用前四族，零点对照从同一列读取。重复比较用 `unordered_arm_pair` 定位，经验等分用 `score_pair` 定位。相同臂对的反向或跨族条目共享证据。测试表的等分签名同时包含该库的校准和测试分数。

- 比较两臂各 192 格。替换格数是 `192 - |左 ∩ 右|`。共同格的选序从第 1 步计，平均绝对位移以共同格总数为分母。重排与换格分别计数。首次分歧在无变化时取 0。入选格中心取 24×24 格坐标的算术均值，行列差以格为单位。位置差另给两轴绝对差的和。
- 分数排名在同阶段、同产品的全体图中按分差从高到低排列，并列取中秩。分层汇总沿用该产品的全体排名，`score_rank_up` 指左臂序号比右臂靠前。AP 按同分块计算，AUROC 的正负同分对计半分。两类齐备的组才出排名指标。
- 语言回答按解码文本开头的独立 `yes`、`no` 或其他归类，保留右到左的九种转移。首 token ID、完整生成 token 序列和原回答文本另外统计变化。完整回答变化还检查两项 log-prob 与停止原因。分差符号单独定义首答案位偏好，零值为平局。
- 汇总按库与产品呈现。混合标签阶段按全体、正常、异常、微小、其余异常和高纹理正常列出实际存在的分层。只含正常图的校准和留一使用全体一层。正常位置漂移同时可看入选格中心和正常得分分布。分位数使用线性插值，标准差使用总体标准差，最邻近秩 q95 取第 `ceil(.95*n)` 小的值。正式测试用同库同产品的签收阈值，严格超过才报警。校准与测试正常图的得分漂移是两个分布的差。逐图配对只在同一分区的同一图内进行。

## 输出

每阶段目录为 `$R/extension/residual_scale/support-v1/<phase>-<dataset>/`，文件与阶段签收保留在执行工作树的忽略目录。

| 文件 | 内容 |
| --- | --- |
| `comparisons.csv` | 编号、比较族、方向、两臂配置、重复臂对和经验等分签名。 |
| `paired.csv` | 图数、异常数、选集和选序变化、格心位移、分数与中秩变动、回答转移，以及适用时的四项报警转移计数。 |
| `scores.csv` | 端点逐产品得分分布和逐图减 AP192 的分布，包含适用的 AP 和 AUROC。 |
| `cal_test_normal.csv` | 测试阶段的同库同产品校准正常与测试正常分布、阈值、实际报警数和测试减校准差。全库行以图等权，阈值留在各产品。 |
| `sources.csv` | P25 及原始来源的签收、索引、矩阵、阈值、分析代码路径及 SHA-256。`execution` 相对 `$R`，`E006` 相对 `$E6`。 |
| `images.npz`、`accepted.json` | 逐图数组按签收样本顺序。收据绑定表、数组、来源摘要、形状与 SHA-256。`--verify` 从签收来源重算并比对精确字节。 |

`images.npz` 的 `keys` 对应原始签收索引；按臂数组由 `arms` 定列，按对照数组由 `comparisons.csv` 的 `pair` 定列。`answer_class` 依次用 0、1、2 表示其他、No、Yes。`twice_product_score_rank` 存双倍中秩。`flags` 的低五位依次是选序、首 token、生成 token 序列、原回答文本、完整语言读出发生变化。`shared_step_distance` 是共同格绝对步次差之和，`centroid_*_sum_delta` 除以 192 得到格心位移。校准和测试的 `twice_cal_midcdf_count` 除以两倍 `cal_product_count` 得到相对于同产品校准正常分布的中秩经验分位。原选序、文本、位置与几何仍可通过 P25 索引和原端点回执追溯。

各表是同批样本的描述性机制分析。固定 λ 网格和端点复用范围沿用 [PLAN.md](PLAN.md)。
