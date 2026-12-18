# P18d　均值融合有两个相邻工作点超过 P3，投票未普遍占优

2026-12-18 北京时间。这里的检出与误报、排序、配对区间均为 local-measurement。[冻结方案](PLAN.md)与[参数清单](results/inventory.csv)记录方法。方法间的解释属 workspace-inference。保留 P13 的四档端点表和 192 行一次回答，比较同档数的单信号、连续融合、合并票数及指定必要信号。所有候选都只利用正常库和当前图像决定选哪套公式，随后读取一次实际回答。

## 相同工作点跨库比较

VisA、MVTec 各列为微小检出 / 误报，分母分别为 722 / 962 与 123 / 467。AUROC 按产品等权。KSDD2 的 AP 覆盖 110 个阳性和 894 个正常样本。VT0787 和 VT0713 按开发集 AP 和 AUROC 分别选定，VT0258、VT0092 是同一开发指标下的单信号对照。其余新路径为事后查表。

| 规则 | 说明 | VisA | VisA AUROC % | MVTec | KSDD2 AP % |
| --- | --- | ---: | ---: | ---: | ---: |
| AP192 | 同预算静态对照 | 299 / 55 | 77.96 | 69 / 17 | 45.51 |
| VT0000 | P3 | 367 / 51 | 84.55 | 83 / 23 | 60.05 |
| VT0787 | 合并 3、4 票，Min4，t=4 | 328 / 46 | 81.91 | 85 / 23 | 60.08 |
| VT0258 | MS1266，Min4，t=3.5 | 324 / 47 | 82.14 | 88 / 25 | 60.39 |
| VT0713 | 合并 2、3 票，Min4，t=2 | 356 / 46 | 84.47 | 92 / 24 | 56.89 |
| VT0092 | MS0025，U4，t=3 | 342 / 52 | 83.43 | 90 / 25 | 58.73 |
| VT0310 | 均值，Min4，t=1.125 | 371 / 51 | 85.20 | 92 / 24 | 53.04 |
| VT0311 | 均值，Min4，t=1.25 | 370 / 49 | 85.27 | 89 / 25 | 53.90 |
| VT0515 | 最大值，Min4，t=2 | 359 / 44 | 85.61 | 90 / 27 | 55.21 |
| VT0453 | 最小值，Min4，t=2.5 | 347 / 48 | 82.65 | 84 / 23 | 61.98 |

[完整比较 · gpu41](results/README.md#f0802) · [开发集 · gpu41](results/README.md#f0807) · [跨库筛查](results/cross.csv) · [回答与诊断曲线 · gpu41](results/README.md#f0806)

- 在 1,320 个网格点中，VisA、MVTec、KSDD2 各有 850、122、15 个严格胜 AP192，前两库共同通过 37 个。三库共同通过 0 个。KSDD2 只有 8 个微小阳性，不以其微小计数挑选。以 P3 为对照，三个数是 2、276、0。
- VisA 仅 VT0310 和 VT0311 同时提高 P3 微小检出、误报不增、宏 AUROC 不降。VT0310 对 P3 的差为 +4 [−43,51]、0 [−26,26] 和 +0.65 [−1.13,2.44] 个百分点，VT0311 为 +3 [−44,50]、−2 [−28,24] 和 +0.72 [−1.07,2.51]。区间来自每指标 1,320 项的 95% 同时半宽。两者相对 AP192 在移去任一产品时仍过线，阈值独立扰动时分别只过 5/9 与 6/9。见[全部比较族 · gpu41](results/README.md#f0814)、[选点区间 · gpu41](results/README.md#f0809)和[逐图覆盖汇总 · gpu41](results/README.md#f0804)。
- 开发集 AP 第一的 VT0787 从 87.12% 到同库测试 60.08%，对应单信号从 86.92% 到 60.39%。测试 AP 最高的 VT0453 仍低于专用检测器。开发表与测试集基准率、难度不同，绝对差不能直接量化过拟合。

## 哪种次序穿过了一次回答

![四档风险与回答的 AUROC 全阈值曲线](results/figures/ordinal.svg)

在 Min4、t=2 下，先要求 MS0924 投票，再由票数决定高档。相对同一张端点表、同一 t 的单独 MS0924，VisA 的档位 AUROC 从 89.47% 到 87.11%，回答 AUROC 从 84.70% 到 84.11%。MVTec 为 93.64% 到 92.03%、95.12% 到 94.91%。KSDD2 为 91.31% 到 87.68%、87.64% 到 86.82%。保留更多票数次序相对二值改善，不足以证明投票胜过固定四档的单信号。

在 $1\le t\le3$ 的预设档位上，四个信号取最大值，VisA 的平均 AUROC 相对四个单信号等权平均提高 0.47 [0.05,0.90] 点（U4）和 0.61 [0.18,1.03] 点（Min4），共同控制 24 项。另两库没有同向越过零的 AUROC 对比。这一参照用的是单信号平均，强于平均不能推出强于最强单项。见[条件平均](results/central.csv)与[扣除偏移对照后的差 · gpu41](results/README.md#f0803)。

VT0310 在 VisA 的档号、实际回答、AP192 只加正常均值差及实际回答扣掉均值差四项 AUROC 分别为 90.66%、85.20%、85.50%、76.55%。只加位移已接近原答，而 KSDD2 的原答还低于位移对照。MVTec 原答 94.75% 高于档位的 91.80%。这符合档内次序能改善或损害排序的解释。两种位移诊断都改动分数定义，不计作压缩方法成绩。见[端点表](results/book.csv)、[排序分解 · gpu41](results/README.md#f0812)和[档位及正常胜率推算 · gpu41](results/README.md#f0813)。

## 复验

三库七分区的 1,321 条路径按完整选择序列去重得到 1,155 种，按[已登记路径 · gpu41](results/README.md#f0798)对照有 686 种首次出现。各分区 529 个 P13 见证的选路、位移和回答完全一致，且校准阈值一致。每库 4,027 列均验签、复算，独立 sklearn 核对共 112,756 组产品分数。协议 SHA-256 为 `29716a04424aec7d18f96632557dd21a0624cb8f32a253489a29f919defe7e00`。详表由[运行回执](results/receipts.csv)定位至 `$R/runs/<run>/report/`。只读原回答的 CPU 回放。日志位于 `$R/extension/consensus/`。

```bash
source ./runtime.sh
cd "$E6/extension/consensus"
"$PY" -B ../operations/control.py run test_votes.py -v
"$PY" -B ../operations/control.py run vote_replay.py replay --verify
for ds in VisA MVTec KSDD2
do
    "$PY" -B ../operations/control.py run vote_assess.py "$ds" --verify --workers 5
    PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/control.py run vote_assess.py "$ds" --mode audit
done
"$PY" -B ../operations/control.py run publish_vote.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
