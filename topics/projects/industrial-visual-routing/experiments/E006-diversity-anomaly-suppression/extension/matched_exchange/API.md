# P60 可重复核算入口

gpu41，E006 独立工作树，CPU。日志与协议在 `$R/extension/matched_exchange`。首次执行先在该路径的独立运行目录中登记，所有长任务使用 tmux。下列按已有签收档复验。去掉 `--verify` 是最初的写入入口。

~~~bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
cd "$E6/extension/matched_exchange"
ctrl=../operations/control.py
"$PY" -B -u "$ctrl" run test_me.py
"$PY" -B -u "$ctrl" run me_run.py seal --verify
for ds in VisA MVTec KSDD2; do
  "$PY" -B -u "$ctrl" run me_run.py "$ds" --verify
done
"$PY" -B -u "$ctrl" run me_report.py --verify
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B -u me_chart.py --verify
~~~

- 协议 `2ff59b2971c83afa0ca165f8d4cb5c36a98c2782539bad6a46933314db39e4a1`。汇总 `dad41c0670167106de23588f2beee66e03f83e5bf88643c6ac8cb0d67c59b368`。日志有 `seal-01`、`pilot-数据集-01`、`study-数据集-01`、`summary-01`、`plots-01`。`$R/control/matched-exchange-数据集-id` 定位 `$R/runs` 内正式目录。分组 00 至 07 依计划中的顺序。每个目录的 accepted.json 绑定数组与元数据。
- [参数](me_data.py) 中 labels(127) 为两个固定动作，其后每个动态条件依次为真实、127 次分产品分区重排、127 次组内再分四层的重排。每次依次 joint、cal、test，均相对 FR，固定端点只有 joint。第 g 个背景的第 j 次重排在不同条件上共用同组排列。种子为 6020261218，按数据集、背景、产品、分区、分层方式分流。两个固定动作和六个语义重合条件共 64 个，62 个有通过 P56 完整筛选的历史坐标，逐位核回原 24 及公共门和原样观察。其余两个留在本轮。
- [逐库读取](me_run.py) 先执行 `q.ix.install()`、`q.u.verify_archive()`，然后 `receipt, arrays=read(d,g,check())`。`main` 逐行八列为微小、误报、AUROC、AP、原 24 原样胜、公共原样胜、原 24 胜次、公共胜次。主库用前三列，KSDD2 只用 AP，未用列为填充零。`bits` 是 2×250 字节，先原 24 项再加六项，按大端展开 2,000 位。每个库独立算胜次，跨库只取三库最低数。主库重校准。每次都含原样未过点。
- `selection` 为产品×10,712×3。末维是校准 FO 数、测试 FO 数、相对同一真实两侧条件的改变数。`loc` 五列为真实两侧条件下标、产品序号、校准接测试的样本序号、是否校准、FP64 分数是否变化。`individual`、`individual_bits` 与其等长，按 main、bits 同式记录每次只恢复一张图。产品名来自回执 products 数组。
- [结果](results/) 中 observed 是 352 个真实读法。permuted 序号分块合计 85,344 个随机读法。matched 的 real 是同条件实际胜次，lower、ties、higher 表示低于、等于和高于实际的次数。p05、p95 分别取 127 个排序值中第 7、第 121 个。group=floor 表示每次先在三库取最低。restored 的 break_majority 和 recover_majority 按严格超过 1,000 算。flips 逐行记录过半判定或原样判定翻转，两个对照面板分列。改变多个位置前不能将单图影响相加。
