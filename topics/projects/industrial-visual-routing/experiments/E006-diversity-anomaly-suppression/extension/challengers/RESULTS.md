# P5　更好的异常定位会不会带来更多检出

2026-12-18，北京时间。Tier 3。按[方案](PLAN.md)及[统计口径](ASSESSMENT.md)在同一 Qwen2.5-VL-7B、同样 576 格中保留 192 行，独立一次语言回答。正式计算 12 个静态端点，全量加入[231 项逐库对照 · gpu41](results/README.md#f0405)。主参照 AP192 是本地适配的 AnoPrune 路径。下文数据为 `local-measurement`，机制判断为 `workspace-inference`。不同压缩方法的本地适配、直接视觉专家和原论文公布的成绩分别解释。

## 全部端点与比较

VisA、MVTec 的预列比较要求比 AP192 微小检出更多、误报不增、宏 AUROC 不降。两库各 0/12 条通过。KSDD2 的主要读数是全异常 AP，6/12 条更高。相对 AP192 的每项指标按库对 12 条一起校正，均没有确定的正向改善。表内两大库为“微小检出 / 误报，宏 AUROC %”，KSDD2 为“全部异常检出 / 误报，AP %”。全部指标和同图得失见[VisA](results/evaluation/VisA/comparison.csv)、[MVTec](results/evaluation/MVTec/comparison.csv)、[KSDD2](results/evaluation/KSDD2/comparison.csv)。

| 端点 | VisA | MVTec | KSDD2 |
| --- | ---: | ---: | ---: |
| AP192 | 299 / 55，77.96 | 69 / 17，89.74 | 45 / 38，45.51 |
| PA_mean5 | 285 / 44，78.76 | 72 / 18，89.94 | 42 / 36，48.66 |
| PA_soft5 | 280 / 40，78.59 | 72 / 18，90.29 | 40 / 33，49.23 |
| PA_image | 278 / 54，77.77 | 69 / 17，89.75 | 46 / 32，47.04 |
| PA_patch | 283 / 48，77.88 | 67 / 17，89.54 | 52 / 56，44.51 |
| PA_local | 283 / 52，77.72 | 68 / 16，89.63 | 39 / 32，44.95 |
| DP_plain | 239 / 50，75.79 | 70 / 23，89.64 | 37 / 41，40.36 |
| DP_ap | 267 / 43，78.07 | 69 / 15，90.13 | 46 / 40，45.46 |
| DP_question | 251 / 48，76.01 | 70 / 12，89.02 | 23 / 40，30.76 |
| FL_plain | 251 / 42，76.60 | 65 / 16，88.93 | 39 / 44，37.29 |
| CA_only | 274 / 42，77.76 | 73 / 17，89.62 | 44 / 34，47.49 |
| CA_res | 277 / 46，78.54 | 79 / 19，90.20 | 53 / 43，49.68 |
| CA_rank | 282 / 49，77.99 | 74 / 21，90.04 | 51 / 44，49.71 |

![单项差值及同时区间](results/evaluation/figures/ap192_differences.svg)

- 只动 A。VisA 的 PA_mean5 比 AP192 少检 14 张，少误报 11 张，同 5% FPR 插值微小召回反而高 2.15 点，同时区间 [−4.42,8.72]。PA_soft5 少误报 15 张，AP 82.49% 比 AP192 高 0.67 [−0.72,2.06] 点。MVTec 中两者均多检 3 张、多误报 1 张，等误报插值检出分别为 80.0 和 79.3，低于参照的 82.65。两种评价回答不同问题。
- 改 D 及 D 与 A 的结合。VisA 上 DP_plain 比 AP192 少检 60 张，引入 AP 图像相关度后少检 32 张。DP_ap 对 DP_plain 的 AP 差 +2.15 [0.77,3.53] 点，属结构对照族。DP_question 在 MVTec 的误报最低，但同 5% FPR 插值微小检出为 74 张。KSDD2 AP 比 AP192 低 14.75 点。问句相关度在三库微小异常图上的平均格级 AUROC 为 55.89、46.12、36.25%，当前信号未有效指向异常位置。DPP 三条的回退步数、集合覆盖守恒误差、软权重分母触底均为零。保留更强任务相关度和其他权重。
- 改 A、D、λ 以及 β 与 C 的联合开启。KSDD2 [开发 · gpu41](results/README.md#f0372)中 CA_res 的 AP 79.21%，同参照 75.92%。测试中为 49.68% 对 45.51%，差 +4.16 [−2.03,10.35] 点。CA_rank 测试高 4.20 [−1.99,10.39] 点，仍低于 PC_MAP_1 的 52.42%。MVTec 的 CA_res 相对 AP192 多检 10 张微小异常 [−4,24]，多误报 2 次 [−10,14]。同误报插值召回差 +6.79 [−9.76,23.33] 点，既有收益方向，也有较宽不确定性。

## 为什么不能用选全比例替代报警

VisA 逐图格级 AUROC，AP192 为 90.25%，五近邻均值为 91.39%，三层同格为 92.12%。把同格信号直接用于 192 格排序，CA_only 在最前 32、64、192 个位置保留全部异常格的微小图为 320、385、505 张。AP192 为 258、308、453 张。但 CA_only 选全后仍漏 293 张，AP192 为 235 张。二者选全分母不同，不能把差值作为同图退步。按同图相对 AP192，CA_only 救回 14 张而丢失 39 张，五近邻均值为 19 和 33。MVTec 的 CA_res 则救回 11 张、丢失 1 张，救回中有 6 张覆盖面积反而减少。详见[覆盖与双向转移](results/evaluation/figures/coverage_transfers.svg)。

[结构与交互](results/evaluation/figures/mechanism_contrasts.svg)中，相对首张模板改为最近整图时，先乘权重与先池化的差上差在 VisA 为 +21 [−8,50] 张微小检出，MVTec 为 +1 [−10,12]。用同格 A 替代 AP 格后，开启 β 与秩 C 的效益差分别为 +2 [−27,31] 和 −6 [−17,5]。两项交互各库各指标的同时区间均含零。不能据此固定一种 C 或从单个 λ 推断整条交互曲线。

## 对后续组合的约束

在[原有 12 对照](../compression/RESULTS.md)外，将本轮全部 12 项加入额外压力测试。VisA 若要逐一胜出，须微小检出至少 300、误报最多 40 且宏 AUROC 至少约 78.76%。MVTec 对应为至少 80、最多 12、至少约 90.84%。KSDD2 仍要求 AP 严格超过 PC_MAP_1。各边界来自不同方法，程序使用未舍入数值。旧结论保留旧筛选名称。新对照含实验自拟分支，不能将其表述为 24 篇论文。

[事后上界](../limits/results/full_binary_summary.csv)枚举同一风险 z≥2 判断下两侧共用的全库端点，在误报不超过 AP192 时，单用本轮 12 项最多检出 VisA 305 张、MVTec 81 张。合并到 225 项后为 367、85，与[原 213 项](../limits/results/factor_binary_summary.csv)相同。允许每产品单独用测试结果挑选，仍与原来相同，为 406、98 张。这里放松了选择规则，使用测试标签找最优，只作诊断。在其他风险量、多档选择、端点响应变化或更严误报条件下仍须重新检验。优先补齐全部 225 条的逐产品正常留一响应，比较高低侧间隔与实际选点。

## 运行和复验

三库校准 11,508 张、测试 4,891 张，另有开发 631 张和正常整图留一 876 张。12 个新增端点共 214,872 次独立回答，另有小试与正常图倒序的 360 次。P5 全部批次合计约 10.19 GPU·h，按进程占用计入总账。已签收并复核 9 个阶段，逐库 231 列 × 全产品按独立 sklearn 复验。三库统计和机制各有 9 张签收表。[输出说明](TABLES.md)含汇总表到原始表的映射。本目录下加载隔离环境，复核评估与图表。具体 GPU 签收源可查各库 `receipts.csv` 和 `.tmp/e006/extension/challengers/`。

```bash
source ../../runtime.sh
cd "$E6/extension/challengers"
for d in VisA MVTec KSDD2; do
  "$PY" -B confirm.py cal "$d" --verify
  "$PY" -B confirm.py test "$d" --verify
  "$PY" -B ../operations/control.py run assess_static.py "$d" --workers 2 --verify
  PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B ../operations/control.py run assess_static.py "$d" --mode audit
done
"$PY" -B publish_static.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
