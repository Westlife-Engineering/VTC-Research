# P13　四档传递能改善排序，报警增量集中在很窄的阈值区间

2026-12-17，北京时间。三库 20 个端点的同图一次回答回放。实测为 local-measurement，解释为 workspace-inference。开发、参数选择和测试均有历史信息暴露。[设计及公式](PLAN.md) · [全量比较 · gpu41](results/README.md#f5716) · [全部 56 条参数曲线 · gpu41](results/README.md#f5719)

## 对照与证据范围

**VisA 的 1,848 个网格点有 1,124 个严格胜 AP192，0 个严格胜 P3。** 严格条件是微小检出增加、误报不增、宏 AUROC 不降。将 t 扫过所有实数后，仅 MS1266 与 Min4 在 (1.423583117151514, 1.436348292323148] 内严格胜 P3。该区间宽度约 0.0128，包含 50 个由图像选路和校准变化决定的状态，增加 1 至 2 张检出，误报均为 51，宏 AUROC 为 85.03%–85.07%。这是事后发现，不能用相邻网格点的置信区间证明。整个扫描在三库均无一段同时满足相对 AnomalyDINO672 的这三个条件。

![VisA 唯一越过 P3 三个门槛的区间](results/figures/detail.svg)

以下为 VisA。分母为微小 722、正常 962。百分数是 12 个产品的等权平均。列示规则在各自主指标上事后选出。跨库检查采用相同配置。

| 规则 | 选择依据 | 微小检出 / 误报 | 宏 AUROC % | 宏 AP % | MVTec 检出 / 误报 | KSDD2 AP % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AP192 | 固定端点 | 299 / 55 | 77.96 | 81.82 | 69 / 17 | 45.51 |
| TR0000 | P3 见证 | 367 / 51 | 84.55 | 86.67 | 83 / 23 | 60.05 |
| TR0717 | 网格检出最多，MS0924、H、2.5 | 371 / 52 | 84.12 | 86.57 | 92 / 22 | 57.75 |
| TR0906 | 网格宏 AUROC 最高，MS0924、Min4、1.375 | 355 / 49 | 85.62 | 86.83 | 93 / 22 | 54.53 |
| TR0447 | 网格宏 AP 最高，MS0025、Min4、1.75 | 357 / 44 | 85.48 | 87.15 | 94 / 24 | 54.53 |
| AnomalyDINO672 | 独立视觉专家 | 359 / 53 | 91.66 | 90.96 | 79 / 40 | 88.06 |

- TR0717 相对 AP192 [救回 100、丢失 28 · gpu41](results/README.md#f5717)，净增 72 [21, 123] 张。相对 P3 为 +4 [−45, 53] 张，误报 +1 [−27, 29]，宏 AUROC 下降 0.43 个百分点。TR0906 相对 P3 的宏 AUROC 增加 1.07 [−0.81, 2.95] 个百分点，检出反而少 12 张。区间均为各库各指标在相应 [1,848 项比较族 · gpu41](results/README.md#f5727) 内的 95% 同时区间。
- MVTec 有 188 个网格点严格胜 AP192，309 个严格胜 P3。KSDD2 对应为 2 与 0，微小图只有 8 张，网格最高 AP 为 61.58%。[VisA 与 MVTec 同时胜 AP192](results/cross.csv)有 44 个点。三库共同胜出的网格点及连续区间均为空。
- 对每条线分别求本线宏 AUROC 和 AP 峰值。要求三库共六个值在同一 t 均离自己的峰值不超过 0.5 个百分点，没有一条线可行。放宽到 1 个百分点有 10 条。此条件只衡量各线内部的取舍，即使接近本线峰值，也可能低于其他方案。[公共区间 · gpu41](results/README.md#f5726)保留全部不相连的段。

![八个视觉信号与七种端点选择](results/figures/grid.svg)

## 机制与下一步判断

1. [端点胜率](results/endpoints.csv)以每产品留一回答估计。同一对端点在不同正常图上比较，VisA 的两端平均胜率增量 G 从 H 的 0.3023 提高到直接最大化时的 0.3125。四档 Min4 的两端为 0.3109，六对最小值的平均为 0.1202，U4 为 0.0030。KSDD2 只一个产品，U4 的最小值为零。故增加档位可能没有引入可区分的回答。
2. 单靠正常端点分布会大幅低估真实排序。TR0906 在 VisA 的[理论宏 AUROC · gpu41](results/README.md#f5732)为 72.92%，实际为 85.62%。这个差中混有同一端点本身识别缺陷的能力。要单独识别图与端点对应的收益，需要进一步消掉该能力的影响。同信号同 t 的 [1,584 项匹配 · gpu41](results/README.md#f5733) 中，VisA 没有微小检出或宏 AUROC 增量同时下界为正的项。简单换成胜率最优的高低两端，未能证明优于 H。
3. TR0906 对 AP192 的 76 次救回仅 5 次的掩码保留面积增加。[仅加均值差 · gpu41](results/README.md#f5729)时该规则为 369/49、85.56%，扣掉均值差后为 270/54、76.51%。三库在实际回答过 AP192 的网格点中，去偏后仍过线的数目均为零。去偏只控制一阶量，不排除局部保留机制。
4. 下一步按两个问题分别做对照。先在同产品、相近风险且端点使用次数不变的条件下打乱图与端点的对应。另在扩张端点前核查正常参考的两端胜率与档间分离度，用新的真实回答检查是否存在能扩大间距、同时保留图内信息的公式组合。当前证据不支持把 1.43 当作跨产品通用阈值。

## 复验

[指纹 · gpu41](results/README.md#f5712)显示 1,849 条含 P3 见证的路径在七分区合计新增 1,527 种分配，历史累计 14,425 种。相同选择必须有完全相同的逐图分数。16 项单元测试通过，81 个与 P9b 重叠的设置逐图、逐分数、逐产品阈值一致。每库 5,611 列（含 64 个旧对照和诊断），[分库签收](results/receipts.csv)后以 sklearn 1.5.2 独立核对 157,108 个产品与分数列组合。

[连续计算签收](results/paths.csv)中 1,014,272 个正常校准状态先于该轮测试封存。测试阶段三库合并后分别为 800,328、407,760、235,192 个状态。[逐产品与总体核对 · gpu41](results/README.md#f5713)覆盖 1,736 组各 33 个 t 的六个指标，最大误差 4.45×10⁻¹⁶ 以内。[完整区间 · gpu41](results/README.md#f5734)和[各曲线包络 · gpu41](results/README.md#f5722)的状态列包含校准事件，不以状态数当作独立样本量。

工作树根目录运行以下复验命令。完整二进制阶梯表按 [paths.csv](results/paths.csv) 定位在 `.tmp/e006/runs/<run>/`。校准表两列为阈值区间右端、报警阈值。测试表为右端、微小检出、误报、全部检出、AUROC、AP、同 5% FPR 微小检出，末列在库级合并时再除微小分母。明细表位于各统计运行的 `report/`，日志在 `.tmp/e006/extension/transmission/`，协议 `d003e94787784ab4eb1729ba21723b88d13df7b97be425e6f62882145ccd61d7`。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/transmission"
"$PY" -B replay_channel.py preview --verify
"$PY" -B replay_channel.py start --verify
for ds in VisA MVTec KSDD2
do
    "$PY" -B continuum.py cal "$ds" --verify
done
"$PY" -B replay_channel.py finish --verify
"$PY" -B replay_channel.py witness
for ds in VisA MVTec KSDD2
do
    "$PY" -B continuum.py test "$ds" --verify
    "$PY" -B assess_channel.py "$ds" --workers 5 --verify
    PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B assess_channel.py "$ds" --mode audit
done
"$PY" -B publish_channel.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
