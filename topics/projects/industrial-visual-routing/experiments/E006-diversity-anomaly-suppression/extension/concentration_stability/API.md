# P28b 复验与表定义

[方案](PLAN.md) · [结论](RESULTS.md) · [P28 位置 · gpu41](../concentration/results/README.md#f0504)

## 文件

- [分组 · gpu41](results/README.md#f0520)与[均值对比](results/improvements.csv)均按轴和 level 选择。group 为 complete、better、grid、median 共 1,841、13、9、26 个位置。其他轴只在 complete 内分组，extra_fp 表示全部 27 次对称产品单删中都少报至少 1，extra_both 再要求每次至少多检 2。segments 按出现位置等权，unique_W 和 unique_pair 在相应组内按原始次序各留第一个相同 W 或 W/G 组合。各自全库一次抽样以同一组 24 项为参照，过线条件完全同 P28。
- `groups` 的 W_all、G_all、Bm_all、L_all、U_all 表示对应臂相对同次 24 项的通过点次，gain、lost 为相对 G 的新增和丢失。same_fp、same_all 参照 [P27b](../reference_floor/API.md)，限制原样对应最强者的身份。AP192 和 beats_G、beats_Bm 只比较一个方法。improve、tie、lose 以每个中点各 2,000 抽过 24 的次数比较 W/G。median 为 W 的比例中位数。固定模式原样复制到各抽。
- [cases · gpu41](results/README.md#f0519) 中 *_rates 为三库各自相对 24 的胜次均比 G 多。*_G_alarms 为 VisA、MVTec 同时平均微小净增、误报不增，*_G_rank 为两库平均宏 AUROC 不降且 KSDD2 平均宏 AP 上升，*_G_all 为二者交集。均差诊断同样处理。all_modes 要求固定、只校准、只测试、联合的平均分别达标。排序差小于等于 10⁻¹⁴ 按同分。表 `improvements` 对相应布尔值求和。
- `results/pairs/<库>` 中每种模式按列或按位置出表。`effects` 是 W 减相同位置 G 或 Bm 的平均差分解，原样项、只换校准增量、只换测试增量、交互项四个加数合为联合均值，另附联合重抽 2.5% 和 97.5% 分位。误报差保持自然方向。`results/transfer/<库>-library.csv` 按位置重放 GG、GW、WG、WW，两字母依次为测试回答、校准线。W 只在原 H 内依据集中度决定是否用高端，G 为 H 内全用高端。`threshold_at_g` 为 GW−GG，`answer_at_g` 为 WG−GG，`threshold_at_w` 为 WW−WG，`answer_at_w` 为 WW−GW。`both` 为 WW−GG。observed 报原样，mean 在 2,000 次仅校准重抽中取均值。g_to_w_* 与 w_to_g_* 为单库微小增加、误报不增的逐次计数。联合答复和单独阈值、单独回答通过的交集分别计数。`*-products.csv` 按产品和实际是否改变端点分列。[汇总](results/transfer_totals.csv)和[产品均值 · gpu41](results/README.md#f0518)按所选位置等权，含无切换图的产品。
- `$R/extension/concentration_stability/protocol.json` 签名为 `b7c16a0abbf26a68270e7da7cbbcf59b8fde603ed45bdc5d77ad59dad7dff0c5`，subset 指向 P28 的列号。`$R/control/concentration-stability-<库>-id` 指向 `$R/runs/<运行号>/panels`，每库 60 块，文件名为首列，下标 0 起。values 为四模式 × 六指标（微小、误报、全异常检出、宏 AUROC、宏 AP、同 5% 微小召回）× 抽样 × 列。counts 在最前加产品轴并保留前三指标，cuts 为产品 × 抽样 × 列。抽样 0 为原样，1 至 2,000 严格配对。模式依次为 fixed、calibration_only、test_only、both。
- `$R/extension/concentration_stability/pairs` 中的 control 与 direct 对应 JSON 中各参照 × 模式 × 抽样 × 列或位置，抽样轴低位优先压位。delta 为直接对手 × 模式 × 指标 × 位置 × 均值和两分位，effects 用五项取代模式轴。`transfer/<库>` 每 32 个位置一组，完整产品报警按位置 × 产品 × 是否改档 × GG/GW/WG/WW × 前三指标 × 抽样，位序见相应 accepted.json。

## 命令

从 E006 独立工作树载入，长任务在 tmux 里执行。原始登记时先用 `st_run.py seal`，再按下列顺序执行无 `--verify` 的版本。当前签收件按以下命令复验。各轮日志见 `$R/extension/concentration_stability`。

```bash
set -e
source runtime.sh
cd "$E6/extension/concentration_stability"
check_st() { "$PY" -B -u ../operations/control.py run "$@"; }
"$PY" -B -m unittest test_st_transfer
check_st st_run.py check
for ds in VisA MVTec KSDD2
do
  check_st st_run.py "$ds" --workers 10 --verify
  check_st st_compare.py "$ds" --verify
done
check_st st_transfer.py --workers 9 --verify
check_st st_summary.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```
