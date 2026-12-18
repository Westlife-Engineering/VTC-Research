# P51 覆盖变换诊断复验

在 gpu41 E006 工作树启动 CPU 进程。P42 和 P47 是两个独立 Run。正式运行放在各自的 tmux 窗口。首次生产去掉 `--verify`。两轮均采用 FR → FO，保持原 L、B、风险和掩码。标签用于诊断既有回答。正式或复验可加 `--workers 4` 并行重建产品读数。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
control="$E6/extension/operations/control.py"
p51_dir="$E6/extension/coverage_transfer"
"$PY" -B -u "$p51_dir/test_ct.py"
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P42 --smoke
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P47 --smoke
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P42 --verify
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P47 --verify
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P42 --readback
"$PY" -B -u "$control" run "$p51_dir/ct_run.py" P47 --readback
```

`--smoke` 在 `$R/tmp` 复算少量已签收位置，第二遍比较临时文件哈希。`--verify` 从已签收的上游证据重算完整位置、NPY 和 CSV，并匹配既有签收。`--readback` 复核既有签收和每个产物的 SHA-256、长度与 NPY 布局。正式目录由 `$R/control/coverage-transfer-p42-id` 和 `$R/control/coverage-transfer-p47-id` 定位到 `$R/runs/<run>`。目录内 `accepted.json` 记载父 Run、冻结源码指纹、输入签收指纹、布局与各产物哈希。

## 汇总 CSV

- `original_scan.csv` 来自原扫描的 FR 和 FO 全域相交，含原样、十二读法及完整判据的双方通过、单侧通过和双方失败。其他表的分母为两侧共同完整位置。P47 分别报告四种 L/B 与合计，合计重新对四组的分数对去重。
- `alarms.csv` 给出微小、正常与全部异常的新增和减少报警数。正常组新增报警是新增误报。只换校准、只换测试、同时换均相对 FR。交互为同时更换的净变减去两个单独更换的净变之和。`thresholds.csv` 分别给阈值差和 FP64 位级变化。`support.csv`、`product_support.csv` 与 `group_support.csv` 给出撤去位置重复后的逐库、逐产品支持，以及原图组报警或分数变化频次。
- `joint.csv` 给出每库两臂在相同原重抽号上的四格胜负，分母为每对 2,000 抽。`bottleneck.csv` 使用各库所得胜次取最低值。并列取全部最低库的位掩码，VisA、MVTec、KSDD2 分别为 1、2、4。三库最低胜次作为三库的边际读数。
- `omission.csv` 中的效应为 FO 减 FR 的平均检出或误报计数，先对单次原始重抽的产品计数求和，再对 2,000 次求均值。单删基于整数总计精确减掉被删产品，每行给出拆掉一个产品后的方向、严格反向和变为持平数。
- `rank.csv` 给出 VisA 与 MVTec 的 AUROC、KSDD2 的 AP 及 1/8 归并结果。KSDD2 的两类测试回答互换按真实标签取列，使用精度对应的共同 FR 作为起点。`precision.csv` 给出严格反向和进入或退出持平的分母与数量，浮点判定沿用绝对容差 1e−14。`low_background_crossing.csv` 在同风险、掩码、状态和 B 且两种 L 各自都共同完整时，将分库方向和三库最低胜次方向同列，并计最低库集合是否改变。`low_background_minimum_sets.csv` 保留两个 L 下四个动作的最低库集合及最低胜次差方向。

`positions` 保留门和风险状态原有重复。`score_pairs` 在所述库或三库联合范围内按有序 FR→FO 原分对去重。`product_score_pairs` 按单库单产品的 FP64 校准和测试对去重，产品之间各有分母。`score_quadruples` 在低档交叉时对四个原分向量联合去重。救回和丢失计数以独立产品内部的原始测试图为单位，原图组频次以组内至少一张图触发为单位。

## 逐项回读

设定 `PYTHONPATH="$p51_dir:$PYTHONPATH"` 后，`ct_run.read("P47", keys)` 返回签收与只读内存映射的字典。键名省略 `.npy`。例如 `("coordinates", "source_positions", "VisA/product-00/events", "VisA/product-00/position_to_pair")` 可查询某个原位置中某个产品的诊断。坐标的四列依次为 L/B 组、P42 门号或 P47 风险轴号、掩码号、风险状态号。P42 后两列为 −1，风险值两端相等。P47 的阈值区间左开右闭。两臂的历史零基位置号按 FR、FO 排列。

- 每个产品的 `code_ids` 按两臂排列，映射回对应父 Run 的 `codeNN.npy`。使用 [P42 码本](../mixture_cube/INDEX.md) 或 [P47 码本](../dual_scale/INDEX.md) 的原产品行表恢复 FP64 分数。对应的 `position_to_pair` 从当前 P51 位置编号取该产品的有序分数对编号。
- 逐产品 `events` 的轴序为产品分数对、干预、图像类别、报警新增或减少。`observed_alarms` 为产品分数对、动作、图像类别。`bootstrap_sums` 为原抽样 1–2,000 的整数计数总和，轴序为产品分数对、动作、微小或误报。`changed_score_rows` 保存每个产品分数对中两侧 FP64 位值不同的校准和测试行数。`ranks` 按产品分数对、动作、精度存储 AUROC。KSDD2 的 `ap` 按产品分数对、精度、原 FR／仅换正常／仅换异常／原 FO 存储。
- 逐产品 `cal_group_frequency` 的轴序为 L/B 组、计数口径、该产品原校准图组。`test_group_frequency` 的轴序为 L/B 组、微小/正常/全部异常、计数口径、事件、原测试图组。P47 频次数组末组为四种 L/B 合计。组编号见私有 `group_ids.csv`。`joint_pair_masks` 是逐库分数对、动作、250 字节的大端位序。其回读由 `position_to_joint_pair` 定位，联合计数与检查条件见签收和 `ct_metrics.py`。
