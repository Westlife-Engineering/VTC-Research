# E001 · 选格覆盖与同题错误

2026-12-21 · gpu41 · Tier 3 授权范围内的 CPU 复算 · `local-measurement` · 事后描述性分析。复用 Real-IAD 设计组、672² 输入和末位投影的原题结果。8 种固定预算路由各留 192 或 72 行，Full 留全部 576 行。设计组含 24 类各 4 对，同类同机位但不同实物。原题有 96 张可见图与 96 张正常图，各有一道二元和类型题。定位覆盖 86 张可见图与全部 96 张正常图。微小组为原掩码面积严格小于图像的 0.25%，有 52 张可见图，其中 47 张有定位题。正常图的微小切片使用冻结题单中与这 52 张可见图匹配的正常视角。[设计题单](../E002-defect-context/QUESTIONS.md) · [质量独立复核](REAL-QUALITY-AUDIT.md)

## 选格留下什么

将 1024² 原掩码按整图几何坐标投到 24×24 的 merger 网格。D 是与掩码有正面积交叠的格，C1 和 C2 是到最近 D 格分别为一格、两格的切比雪夫距离环，其余归入其他。任一命中和完整保留按视角计数。格召回是所留 D 格占全 D 格的比例，面积召回是所留格内的掩码面积占原掩码面积的比例，结果均按图等权平均。正常图只统计自身作答和误报。Full 的 96 张可见图平均有 7.32 格 D、16.54 格 C1、24.64 格 C2。[E002 网格与掩码实现](../E002-defect-context/diagnostics/geometry.py) · [覆盖表](results/route-coverage/coverage.csv)

![Full 和 16 个路由配置的 D、C1、C2 和其他行占比，以及可见图任一命中、完整保留和微小组完整保留比例。](results/route-coverage/row-coverage.png)

**Balanced 命中更多视角。** 同为 72 行，Balanced 在 61/96 张可见图命中 D，Uniform 为 34/96。微小组为 27/52 和 15/52。逐图平均选中 D 格数分别是 0.81 和 0.85，完整保留为 1/96 和 2/96。两者可见类型均答对 7/96 题，Balanced 与 Uniform 的定位分别答对 18/86 和 13/86，Full 为 24/86。[覆盖表](results/route-coverage/coverage.csv) · [同题表](results/route-coverage/outcomes.csv)

**AP192 和 P61 的覆盖与检出差异。** 72 行的 AP192 与 P61-160510 分别保留 89.8% 和 66.7% 平均缺陷面积，每图平均保留 5.96 和 4.15 格 D，完整保留 47/96 和 22/96。两者可见定位都答对 34/86，P61 的可见类型为 20/96，AP192 为 16/96。共同阈值下 P61 检出 60/96、误报 12/96，AP192 为 47/96、16/96。零阈值下 P61 为 34/96、4/96，AP192 为 35/96、6/96。Full 在两个阈值下分别为 30/96、7/96 和 12/96、0/96。库权限、匹配和路由同时变化。[覆盖表](results/route-coverage/coverage.csv) · [同题表](results/route-coverage/outcomes.csv) · [库规则](REALBANK.md)

![逐图平均掩码面积保留与严格可见类型、严格可见定位、共同阈值检出和正常误报的关系，虚线为 Full。](results/route-coverage/coverage-and-outcomes.png)

## 按同图的 D 保留情况复看

**保齐 D 的题仍经常答错。** 72 行 AP192 在保齐 D 的图上答错 35/47 道类型题和 20/42 道定位题。相对这些同图的 Full，类型改对 6 题、改错 0 题，定位改对 10 题、改错 2 题。72 行 P61 改对的 14 道定位题中，有 10 道属于只保住部分 D 的图。改对的 10 道类型题中，有 6 道属于保齐 D 的图。8 张没保住 D 的可见图有 4 张在共同阈值报警，零阈值报警为 0 张。[同题表](results/route-coverage/outcomes.csv)

下表每格为 P61-160510 72 行的错误数／适用题数，括号为相对同题 Full 的错转对／对转错。检出列的错误是漏报。分层由 P61 在该图的选集决定，Full 的题目随该图一起进入同一层。

| D 保留情况 | 可见图 | 类型错误（改对／改错） | 定位错误（改对／改错） | 共同阈值漏报（补回／丢失） | 零阈值漏报（补回／丢失） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 22 | 13/22（6／0） | 13/20（3／1） | 10/22（5／0） | 13/22（7／0） |
| 部分 | 66 | 55/66（4／1） | 33/59（10／3） | 22/66（21／0） | 41/66（15／0） |
| 无 | 8 | 8/8（0／0） | 6/7（1／0） | 4/8（4／0） | 8/8（0／0） |

严格生成只接受去首尾空白后的合法单字母或大小写无关的 Yes/No。所有 17 个配置的原生二元生成均为 192/192 无效。明确误报和真阴性均为 0/96。共同阈值使用独立 Full 校准，首位分数差严格大于 −0.8750000298023224 才报警。零阈值对同一分数差用严格大于 0。单句点敏感性另列在同题表。正常误报事件的 `gained` 与 `lost` 表示相对 Full 的新增与消失误报。[评分规则](REALSCORE.md) · [同题表](results/route-coverage/outcomes.csv)

D 与局部环描述空间位置。选中的 merger 行可能已从视觉塔接收其他空间位置的信息。完整、部分、无 D 的子样本由路由行为决定，图像难度、缺陷面积、部件上下文和库都可能共同影响结果。自动题依赖现有掩码与象限真值。这里没有人工签核的关系和结构题，也未在独立批次确认这些关联。等时部署仍需检验实际耗时和同题质量。[E001 报告](REPORT.md) · [E002 设计](../E002-defect-context/PLAN.md)

## 复算与证据

[证据锁](results/route-coverage/evidence.json)记录输入和代码摘要、两个冻结阈值、报表与图件的 SHA-256。核验 22 个回执和 25,892 条已有记录，从中取 17×566 条同题末位记录分析。逐图核对原题视觉输入与实际选集，复核 96 份掩码，使用原生生成和保存的首位 logits。与冻结导出逐项核对了 17 行预算、17 行原题覆盖、680 行质量计数、340 行二元混淆格、400 行对 Full 的双向正确性变化和 96 行双向报警变化，涵盖 16 个路由配置与相应的 Full。分层表按 `d_state` 展开并核对能还原总计。表内零分母表示该层无适用题。所有逐题、选集与掩码留在执行端。

独立复核状态为 `verified`，范围仅为本批原件与汇总的一致性。第二条路径把 1024² 掩码像素沿双轴各重复三次，在 3072² 整数格上按 128² 分块，直接回读作答和选集，核对全部 51 行覆盖与 1,530 行分层计数。三项 CPU 测试通过，按下方命令重建的两张图和三份数据文件逐字节一致。

从 gpu41 的 E001 实验目录运行。画图复用 [E003 的依赖与锁定字体](../E003-real-iad-scorer/CURVES.md#复算与复核)。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated:$PYTHONPATH"
out=$(mktemp -d "$IVT_RUNS/tmp/e001-route-coverage.XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
taskset -c 112-114 "$PY" -B -m unittest discover -s tests -p test_route_coverage.py
taskset -c 112-114 "$PY" -B route_coverage.py \
  --runs "$IVT_RUNS/E001/scoring/design-v1-runs.txt" \
  --output "$out/results" --fonts "$IVT_RUNS/provenance/plot-fonts"
diff -rq "$out/results" results/route-coverage
```
