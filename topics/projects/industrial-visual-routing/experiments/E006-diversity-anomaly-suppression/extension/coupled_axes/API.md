# P24b　证据字段与复核

在 E006 目录加载 `runtime.sh` 并进入 `extension/coupled_axes`。在独立 tmux 窗口内复算已验收的文件。输入沿用 [P24](../switch_effects/API.md) 及 [P23b](../gate_precision/RESULTS.md)。

```bash
run_axes_check() { "$PY" -B -u ../operations/control.py run "$@"; }
run_axes_check ca_retry.py check
run_axes_check ca_retry.py run --workers 4 --verify
run_axes_check ca_report.py --verify
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B charts.py --verify
```

`$R/extension/coupled_axes/seal.json` 为首次封存。`alarm-dimension.json` 锁定首轮日志、已完成的输入与修正。`$R/control/coupled-grid-id` 指向 `$R/runs/<run>`。`accepted.json` 记录数据哈希，`validation.json` 关联修正与签收文件。复算保持初始数据原样。第一次 `ca_compute.py run` 报错时，含并列的报警留了全部方法，比较端只接收 W。`ca_retry.selected` 从原张量提取 W 这一页，按原索引与 P23b 比较。运行和复算均会重测所有锚点，核查原有文件。

## 共同轴与四角

`results/directions.csv` 的 index 为 0 起始的线序，先低档再高档。D 的 base、res 为原多样性、十近邻残差，A 固定原值。ZO 为关闭抑制，F 为固定 β=0.1，L 从 0 到 0.2 线性变化。O 为原 C，R 为秩 C。门限等于风险值时进高档。`rectangles.csv` 中 i0 至 i3 指向基准、改第一项、改第二项、两项都改。x 为所属信号下共同位置。`per_signal/*_lines.csv` 将 16,400 个状态的每个条件汇总成状态数、段数、最大宽度、对应端点。整段无界时宽度和端点为空，未通过时宽度 0。`*_intervals.csv` 含完整 24、12 种读法均过、另有少检一张多报一张余量三组的全部成功段，first 与 last 均包含。

每个信号一个 NPZ。`joint` 和以库名命名的轴均为右端点，最后一项正无穷。库内位置为 `np.searchsorted(轴, joint)`。`joint_first` 和 `joint_values` 在展平的线 × 状态阵列上按行保留首值和每次变化。展开时对索引追加 900 × 16400 并求相邻差，以差为重复次数，将取值逐行展开，重排为 (900, 16400, 3)。末轴分别对 AP192、前 12、全部 24。取值从低到高 12 位依序为报警（原分、最近 1/8 严格、最近 1/8 含并列）、VisA 与 MVTec 宏 AUROC（原、归并）、KSDD2 AP（原、归并），AP 变化最快。原分位为 1，全部通过为 4095。

库名前缀的 `_mask_first` 与 `_mask_values` 按各库轴长同法展开，VisA / MVTec 的 5 列依次为三种报警组合、两种 AUROC，KSDD2 的 2 列为两种 AP，每位是一项对照。`_alarms` 为 3 种报警各自的微小检出、误报，`_rank` 是两个精度的本库主排名。各对照从低位起为 V、AN16、AP192、SETS_VLM、ADORE_SINGLE、ADORE_RANK、MMR_A_FIRST、MMR_A_NORM、KEEP_GRID、DINO192、PC_MAP_1、PC_MAP_5、PA_mean5、PA_soft5、PA_image、PA_patch、PA_local、DP_plain、DP_ap、DP_question、FL_plain、CA_only、CA_res、CA_rank。文本 mask 从左至右同序。

`*_interactions.csv` 的 code_j 用 1、2、4、8 依次表示四角是否通过，取和编码，只有共同变动通过为 8。lost 为至少一个单项通过而共同变动失败。`*_differences.csv` 记录四角原指标上的差中差与两种改变顺序的条件增量均值，正负按原指标数值，误报减少更好。signflip 为两次条件增量严格异号的状态数，容差 1e−14。`changes.csv` 给出两个例子每次编码改变的连续区间，`corners.csv` 包含三个指定门限的原值和条件增量。

## 锚点与单删

`anchors.json` 给出锚点顺序。`anchors.npz` 的轴见 [ca_anchors.py](ca_anchors.py) 开头定义。每库内依产品排序，VisA 为 candle、capsules、cashew、chewinggum、fryum、macaroni1、macaroni2、pcb1、pcb2、pcb3、pcb4、pipe_fryum。MVTec 为 bottle、cable、capsule、carpet、grid、hazelnut、leather、metal_nut、pill、screw、tile、toothbrush、transistor、wood、zipper。KSDD2 为 surface。删除产品的三个余量依次为微小差、误报节省、宏 AUROC 差。KSDD2 单删只在原档内重算。低档偏好取 L−U，高档取 U−L。

`checks.csv` 中 anchor 指门限来源，实际端点看 low、high，reverse 将二者倒置。rules 为 W 胜 24 项的读法数，omissions 为两个库分别删产品后本库通过次数的和。iso_gain 为两库的 W 在 5% 误报率插值微小召回都严格高于 Bm。passed 还须胜全部 24 项、两档两指标在两精度偏好均正确且高档 AP 每次单删通过。passed_stronger 加上两档两指标所有单删，stable 改为在 passed 上加 12 种读法均通过。AP、AUROC、等误报率召回采用 0 到 1。`counterfactual.csv` 原始读法覆盖所有 12 个实测或诊断对照。`replay.csv` 回放 P24 459 个原点，`replay_groups.csv` 按原来源汇总，一点可以对应多个来源。
