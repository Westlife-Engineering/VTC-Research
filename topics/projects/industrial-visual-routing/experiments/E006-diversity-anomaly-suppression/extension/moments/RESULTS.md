# P12　两边都换掉 AP192 后，保留前六格的收益有多大

2026-12-17，gpu41，Tier 3。下列数据均为 local-measurement。与 [P11](../matched/RESULTS.md) 相同，使用已有 20 个端点的回答，每图一次 192 行。此次双方都换到其余 19 个端点，先决定路由再查真实回答。点位均为本批数据上的探索。详见 [设计与检验](PLAN.md)。

**结论**　在 VisA 上，要求两边都换，保留三层同格异常分前六位置较多的一侧依然检出更多微小缺陷。加上二阶约束后，同时区间已包含零。最严一档仍多留约 20 个百分点的微小缺陷面积，却没有清楚的报警收益。MVTec 的检出差方向也随档位变化。单独提升这个空间指标暂不够支持替换 AP192。

## 一个代理，四种匹配强度

[U53](../matched/results/utilities.csv) 的高低两侧均不使用风险触发。下面是 [252 对五种子均值 · gpu41](results/README.md#f2912) 中的四对。检出差为高侧减低侧。方括号为逐指标、逐库涵盖全部 252 对的 95% 同时区间。面积差与宏 AUROC 差按逐图独立抽取的精确概率计算，单位为百分点。

| VisA 约束累加 | 高侧第一条 | 高侧检出 / 误报 | 检出差及区间 | 误报差 | 期望面积差 | 期望宏 AUROC 差 |
| --- | --- | --- | --- | --- | --- | --- |
| 都换 | MP0531 | 277.8 / 48.6 | +32.6 [6.19, 59.01] | −2.6 | +36.68 | +2.00 |
| 正常均值 | MP1121 | 270.8 / 47.6 | +28.6 [2.19, 55.01] | −7.2 | +35.92 | +1.20 |
| 二阶量 | MP1711 | 274.6 / 49.2 | +22.4 [−4.01, 48.81] | −7.2 | +31.76 | +0.89 |
| 再匹配八个 CDF 点 | MP2301 | 268.4 / 51.0 | +14.4 [−12.01, 40.81] | −2.6 | +19.99 | +0.46 |

[逐档变化 · gpu41](results/README.md#f2897) 为 −4.0 [−30, 22]、−6.2 [−32.2, 19.8]、−8.0 [−34, 18] 张。约束改变了两侧选中位置和保留强度，差距缩小无法直接解释为回答偏移的因果份额。P11 多留侧有 707/722 张微小图仍用 AP192。P12 该代理两侧的名义起点都被排除，另用 [实际相同输入 · gpu41](results/README.md#f2917) 查不同名称的重合。MVTec 最严档面积差 +20.54 个百分点，检出差 −7.4 [−20.0, 5.2] 张。

独立复核后回查了反方向的证据。[MP1711 扣除正常回答均值差 · gpu41](results/README.md#f2910)后，高侧对低侧仍多检 26.4 [0.8, 52.0] 张。这个诊断使用额外的分数校正，支持保留空间机制假设。它不能证明实际回答中有相同大小的收益。后续应固定共同可行的前六格保留差和相对 AP192 的换格数。

![前六格覆盖与报警](results/figures/six.svg)

## 全量规则

- [2,520 条逐种子规则和对照 · gpu41](results/README.md#f2896) 中，VisA 有 0 条同时满足比 AP192 检出更多、误报不增、宏 AUROC 不降，微小检出最高 296/722，AP192 为 299/722。MVTec 有 142 条，KSDD2 有 0 条。微小分母依次为 722、123、8。各库按 [逐产品阈值 · gpu41](results/README.md#f2919) 独立校准。[交叉核对](results/cross.csv) 另列阈值扰动。
- VisA 在二阶匹配下仍有一对宏 AUROC 同时下界为正。MP2371 起的 U03 风险正向相对反向为 +1.59 [0.03, 3.16] 个百分点，期望微小面积差 −0.09 个百分点。检出差 +15.4 [−11.01, 41.81]，误报差 +3.8。最严档 67 对中没有微小检出、宏 AUROC 或 AP 任何一项同时下界为正。
- KSDD2 按全体图像 AP 看，最严档 67 对中有 14 对同时下界为正。U09 以原始抑制信号、β=0.1、权重 16 衡量候选集，MP1861 起的高侧 AP 均值 47.89%，较低侧高 9.73 [3.56, 15.89] 个百分点，误报差 −2.6。[同一高侧对 AP192 的 45.51% · gpu41](results/README.md#f2909) 则为 +2.37 [−3.78, 8.53] 个百分点。
- [约束核查 · gpu41](results/README.md#f2895) 中最严档所约束各量的最大绝对残差低于 4×10⁻¹²，其余阈值的经验分布差最大仍为 0.1061。控制对象是有限正常库的端点分布，未控制同一端点对不同缺陷的反应。五个种子共享相同图像。上面的同时区间不覆盖跨轮挑选。

![全部 59 个固定方向代理的覆盖和排序](results/figures/spread.svg)

## 证据和复验

[规则表](results/inventory.csv) · [分配指纹 · gpu41](results/README.md#f2893) · [全体诊断 · gpu41](results/README.md#f2905) · [逐产品 · gpu41](results/README.md#f2894) · [仅加偏移 · gpu41](results/README.md#f2908) · [扣除偏移 · gpu41](results/README.md#f2910) · [风险交互](results/risk_control.csv) · [抽样期望 · gpu41](results/README.md#f2901) · [三库验收](results/receipts.csv)

协议 `67dfe835cdb08aa7bbceca7c8f7535441a11e2cf14bd5876703187636ee6aa61`。CPU 读入已封存分数。10 项测试，开发、三库校准和测试各自验签，三库各 7,627 列，含原 64 项、P3 回归和仅加或扣去偏移的诊断。逐产品 213,556 组指标经独立计分核对。运行目录由 `.tmp/e006/control/moment-*-id` 定位，日志位于 `.tmp/e006/extension/moments`。在 E006 工作树根目录运行以下命令。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/moments"
"$PY" -B replay_moments.py preview --verify
"$PY" -B replay_moments.py replay --verify
for ds in VisA MVTec KSDD2
do
    "$PY" -B assess_moments.py "$ds" --workers 5 --verify
    PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B assess_moments.py "$ds" --mode audit
done
"$PY" -B publish_moments.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
