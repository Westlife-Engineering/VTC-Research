# P29b　复验与表说明

在 E006 目录启动 tmux，沿用本次 CPU 环境、原始图组和已签收的 P29 与 P28。下列命令用于复验，初次产生结果时去掉 `--verify`。协议的文件签名绑定基线、当前授权、参考校准和分区。`profile` 固定全部状态与别名，`recheck` 则一次独立复算三库。

```bash
set -e
source runtime.sh
cd "$E6/extension/lambda_levels"
verify_levels() { "$PY" -B -u ../operations/control.py run "$@"; }
"$PY" -B -m unittest -v test_ll test_ll_mechanism
verify_levels ll_run.py profile --verify
verify_levels ll_run.py recheck
for lib in VisA MVTec KSDD2
do
    verify_levels ll_run.py "$lib" --workers 3 --verify
done
verify_levels ll_mechanism.py --verify
verify_levels ll_stats.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B charts.py --verify
```

## 观测单位

用 [P29](../three_actions/PLAN.md) 的 H05 和 CP30、31、34、35。H05 为 MS0297 ≥ 1.32，四种集中度都来自第 8、16、24 块，分子和分母分别取前 24/96、48/192、3/576、12/576 格。CP≥u 为集中侧。W 的 λ 三位码依次为低风险、集中、分散三种情形。所有位置固定 D1 十近邻残差、原 A、固定 β 0.1、原 C。公式仍为 $D+\lambda[A-\beta C]_+$，一图只走一端，不改提示、预处理、行数、位置和读出方式。

- [cases · gpu41](results/README.md#f2156) 的 LL 表示 2/4/8。945 个点有 929 个完整交集内状态以及 16 个相邻状态。`state` 是联合轴零起始下标。`left` 到 `right` 左开右闭。`begin` 和 `end` 是所在完整段下标，首尾都包含。`center=1` 为实数段中点。LM 是在各中点另加的其余 5 个三档排列。部分列仅在原 945 个状态提供，LM 结果看 [paired/overview · gpu41](results/README.md#f2222)。
- [aliases · gpu41](results/README.md#f2155) 关联 [columns · gpu41](results/README.md#f2157)。前 24 列是同协议对照。W2 把分散端改成低端，W2B 把集中端改成低端，GU 和 GB 为高风险只用集中端或分散端，Rev 交换两端。L、U、B 是三个常量。Bm 取 L 分数并加上所在产品的目标端与 L 正常留一均值差。Bm 只用作解释。[policies](results/policies.csv) 列全部 108 个位置与模式组合，含退化和别名。未将不同命名计为不同读出。
- [配对结果](results/paired/policies.csv) 的 raw 取原始分数，VisA、MVTec 分别同时要求微小检出高于 24 项的最大值、误报不高于最小值、宏 AUROC 不低于最大值，KSDD2 全异常 AP 高于最高项。full 还检查主库原分、1/8 归并严格与含等号计数、两种排序读法、多检至少二、少报至少一、等 5% 误报微小召回、对称删一产品，KSDD2 两种 AP 均严格胜出。数值临界按 P29 的精确 AP 检查。主库与 KSDD2 是同一组参数。
- `best24`、`AP192` 和 `wins_*` 是 2,000 次校准与测试联合重抽中再次通过**原分**相应要求的次数。按每次抽出的图组重新决定阈值及对应最强对照。`best21` 去掉三项用外接热图的对照。`smallest24` 为三库 best24 最小值。`*_more_everywhere` 为三库保持率均高于该项，`over_*` 为三库原分均胜该项，分母不一致。`simpler_max` 在同位置的 W2、W2B、GU、GB、L、U、B 中分别按库重新取最高。`only_fp` 是微小和宏 AUROC 已过但误报未过的重抽次数。
- `results/paired/<库>` 下 quality 逐读出，summary 逐位置，contrast 给出 W 减对照的点值、2.5% 和 97.5% 分位及均值。omissions 给出删去产品后与重选对照的最小改进方向为正的余量，fp 用对照减 W。`results/mechanism/<库>` 给出每个位置、六个对照及两种严格读分。opponent 为对照，cal_only 和 test_only 分别只换成 W 的校准分或测试分，cal_and_test 两者均换。entered 和 exited 均相对原对照。interaction 为一起换的改变量减两个单换改变量。按产品表分片每 80 个位置一份。

## 原始凭据

`$R/extension/lambda_levels` 下 `accepted.json` 的签名为 `63ef58193d4361600a92b494a2f76e4a53722876aec336a1ccc8e6f57e07e1d3`。`paths.npz` 的 branches 逐位置存分支，0、1、2 表示 L、U、B。instructions 用 [P29 的端点次序](../three_actions/tri_select.py)记录各列实际选择。stops 含每库校准、测试的累计张数。三库同名数组是 945 个来自原扫描的 13 项读数。

- `$R/control/lambda-levels-{raw,paired}-<库>-id` 分别指向 `$R/runs` 下原始分与配对结果。readout.npz 含 cal、test、逐产品阈值和计数、单删余量和全部读数判据。quality 前 7 项依次为原微小检出、原误报、原全部检出、归并含同分微小与误报、归并严格微小与误报。后 6 项是原分、归并后各自宏 AUROC、AP、等 5% 误报微小召回。batches 的 draws.npy 依次是微小检出、误报、全部检出、AUROC、AP、等 5% 微小召回，索引 0 为原样，其后 2,000 次重抽，末维为批内列。
- `paired/accepted.json` 绑定表和额外数组，摘要 `2696e5da4332a2f0d59466517150e51c95ac0de289c8584b7cca8a0d460dc00a`。逐库 NPZ 中 differences 为位置、对照、指标、统计量。alarms 为位置、对照、真值、报警事件。beats 按位置、对照、抽样低位优先压位，保留 2,001 位。valid 标明比较可用性。轴序见签收。`mechanism/accepted.json` 摘要 `5819ec67b2e3cfe66e90aa6b0e4d646b91b5f1f709a3954fd842f686c89544e7`，绑定各产品交换的表和数组。
