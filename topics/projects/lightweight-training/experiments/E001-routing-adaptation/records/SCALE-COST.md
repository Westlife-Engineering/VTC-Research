# 数据扩充路径的监督量与成本

2026-12-28 · GPU41 · Tier 3 · local-measurement。沿用[训练覆盖的计数定义](SUPERVISION-LEDGER.md)、[数据规模与优化问题](TRAINING-DIRECTION.md)和训练、选步、复查隔离。此处将已核验的每条分叉的输入、时间与选择合到同一张表。[实现](../lt/scale_account.py)读取已冻结的选步摘要、训练分段、逐步更新计时和登记摘要，重新核对每个终点前的曝光与最终记录。分段顺序不连续、记录的学习率或监督数不符、输入或时长证据不一致时拒绝生成。[五项合成测试](../tests/test_scale_account.py)覆盖上述部分错误与重复计费。

- 一条路径从相同父项分出若干训练终点。每级按检查点计累计独立工件 objects、待检图 images、不同 RGB、正常参考工件 ref_objects 与不同参考图 refs、待检与参考配对 pairs、不同题号 qids、图与语义字段组合 semantic、不同题面 prompts、路由压缩视图 route_views、实际待检压缩输入 query_inputs、双图输入 visual_inputs。换序、改参考、改问题有不同含义，详见每个实验的训练审计。上述维度不能相加。
- events 是工件曝光，questions 是三问实际监督次数。视觉token 按送入语言模型的每题待检 64 个、参考 16 个累计。单张图只算一次视觉编码并不意味着三个单问只消耗一次语言模型输入。packed、padded 分别保留实际有效与补齐长度。
- step 与 nonzero_lr 分列，当前扩量组均为恒定学习率。suffix_grad_mean 是后缀更新前梯度范数的算术平均，suffix_update_length 是后缀每步参数位移范数之和，不能当作起点至终点的净距离。selected=1 表示由独立选步组决定的该路径最小损失步。
- full_step_s 包含继承段的逐步用时，suffix_step_s 只计分叉后至该检查点的更新。相同的父训练被多个分支反复列出，各独立分支的可达成本可直接读取。比较实际新增支出时只汇总 suffix_gpu_s，每条分叉只在末点记录一次，包含该分叉从进程加载到退出的完整时间。中间检查点的空格表示未独立运行，不能当作零秒。缓存、选步试算、复查和部署均在其他运行中单列。所有时长限这组作业，不能当作部署时延。

## 已验收

| 分支 | 选步路径数 | 表中检查点数 | 分叉训练 GPU·h | 输入摘要 |
|---|---:|---:|---:|---|
| [DScale3](../results/scale3_ledger.csv) | 6 | 24 | 1.28367 | [新工件、换机位和重放](SCALE-RESULTS.md) |
| [DScale4](../results/scale4_ledger.csv) | 8 | 32 | 1.70940 | [同图换路由、参考和选项](VIEW-RESULTS.md) |
| [DScale5](../results/scale5_ledger.csv) | 6 | 36 | 2.10920 | [更长训练与正常件扩充](LARGE-RESULTS.md) |
| [DScale9](../results/scale9_ledger.csv) | 4 | 16 | 0.85423 | [重放工件的产品配平](BALANCE-RESULTS.md) |
| [DScale8](../results/scale8_ledger.csv) | 8 | 32 | 1.70908 | [数据与学习率](RATE-SCALE-RESULTS.md) |
| [DScale7](../results/scale7_ledger.csv) | 8 | 32 | 1.71343 | [原题改写和半幅定位](AXIS-RESULTS.md) |

以 DScale3 为例，其他组的 `--selection` 和 `--sha256` 对应各自选步目录和 summary.json 摘要。

```bash
source ./env.sh
out="$LT_ROOT/tmp/scale3_$(cat /proc/sys/kernel/random/uuid).csv"
"$LT_PY" -B -m lt.scale_account --study 3 --selection "$LT_ROOT/scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c" --sha256 a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830 --out "$out"
cmp "$out" results/scale3_ledger.csv
```

## DScale4 同图再训练

[第 384、480、576、672 步的实测](../results/scale4_ledger.csv) · [曲线和证据](VIEW-RESULTS.md)。累计至 672 步，各臂均为 3,072 件不同工件、3,072 张不同待检照、9,216 个图题组合，曝光 5,376 件次和 16,128 题次。192 步增量的等成本主比较另取 576 步记录。

| 后缀 | 参考工件 / 参考图 | 待检与参考配对 | 题面字符串 | 不同待检压缩输入 | 不同双图输入 |
|---|---|---:|---:|---:|---:|
| 原样重放 | 24 / 120 | 3072 | 3177 | 3072 | 3072 |
| 任一轮换 | 24 / 120 | 3072 | 3177 | 5376 | 5376 |
| 新参考 | 48 / 240 | 5376 | 3177 | 3840 | 5376 |
| 选项换序 | 24 / 120 | 3072 | 5442 | 3072 | 3072 |

更换参考还使其中 768 张待检图的压缩输入改变。轮换增加 2,304 种待检压缩输入，没有增加待检实物或原图。换序使题面增加 2,265 种，原始问题 ID 及图与语义字段组合数不变。参考更换只作用于待检视觉token 的选取和参考视觉token，不更改真值。
