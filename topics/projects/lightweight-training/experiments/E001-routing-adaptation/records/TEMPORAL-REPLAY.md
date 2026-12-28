# V7f · 同轨迹位移的构造与核验

2026-12-28 11:10 UTC · GPU41 · Tier 3 · local-measurement。这里只记录 CPU 准备。新增 GPU 推理未计入，不能从合成前向推出质量。[比较方案](TEMPORAL-SHIFT.md)在估计前另存 `$LT_ROOT/scores/v7f-prereg/TEMPORAL-SHIFT.md`，SHA-256 为 `894243dab5f5e6ef8938cb4b139ce06b94dcb33c947218d59885e1ff9b0b27d9`。

## 同轨迹的 d

[估计程序](../lt/temporal_mean.py)从 [V7d 训练输入](DECAY-MEAN.md)复用 `profiles.pt`，只取每个待检视觉token 的八维分数。输入 SHA-256 为 `e2498489e02c6ec36ea5a0b5babb392604f732a1217bab5162d3cf68d82458be`。两条 V3 训练路径先形成相同的 M 输入，再按特征添加不同的 C 输入，见 [add_evidence](../lt/evidence.py)。对两份混排日志分别核对 tune 的工件、支持、题号、训练顺序和选点，两份记录的选择、来源、视觉token 特征摘要与锚点信息均相同。与原 GPU 记录的已选分数最大绝对差 6.56×10⁻⁷。原记录缺完整分数场，不能核对全部八维输入的逐值误差。

每种特征取本行同一训练 Run 的 144 和 192 步，两次都在同一批 24,576 个待检视觉token 上计算 M。先算早晚两端的平均输出，再用早减晚。没有加载 V6 的投影、V7d 的位移或开发均值。

| 特征 | V3 训练 Run | ‖d‖₂ | 文件 |
|---|---|---:|---|
| v_peak | `20261228T042332Z-gpu41-1e5ddc72844c48b4946a8f99efc511d5` | 9.59527111 | `v_peak.pt` |
| v_delta | `20261228T042332Z-gpu41-27969829a7984a418bbb88113ed257a6` | 6.56833172 | `v_delta.pt` |

`$LT_ROOT/scores/v7f-mean/summary.json` 含训练证据、清单、流、四个检查点、估计脚本与两个向量的 SHA-256。首次以 `-m lt.temporal_mean --write` 在新目录生成，之后按下方摘要复算，两个 FP32 向量均逐值相同。CPU 新增 GPU·h 为零。

## 预检和评分

[重放程序](../lt/temporal_shift.py)读取 [V5 回执](TUNE-EXCHANGE.md)，分别还原 LL、EL。初版比较整个面板记录，因记录还含两个检查点各自的预测摘要而拒绝。对照 [V5 的 read_eval](../lt/tune_exchange.py) 后改为逐臂核验原预测与证据摘要，跨臂只核对共同输入布局和附加特征摘要。两组、两种特征均通过。对四个新处理逐项核验只有 `up.bias` 改变。用原权重和合成 FP32 输入，含内容掩码的完整 Adapter 前向相对预期加减 d 的误差均 ≤4.77×10⁻⁷。

[五项合成测试](../tests/test_temporal_shift.py)覆盖均值符号、晚期内容固定、父权重不变、未知选项、配对方向、越界、AUROC、缺臂与重复工件。再用 EL 占位 plus、LL 占位 minus 检查评分。分别与自身比较的点估计差、区间和首符号分歧均为零。原 LL → EL 的可见三问全对复现 V5，v_peak 为 21 → 37，v_delta 为 33 → 37，分母各 192。占位只用于评分自查。以上日志见 `$LT_ROOT/scores/v7f-prereg/` 下的 `estimate.log`、`verify.log`、`precheck.log`（首轮拒绝）、`precheck-2.log`、`tests.log` 和 `controls.log`。

在 E001 下复核已执行的 CPU 准备，可运行下列命令。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 36-38 timeout 1300 "$LT_PY" -B -m lt.temporal_mean --verify 7ba93c17b74cb9190765e8a3a9495e5016bdea8ae38b953833b83e7d1d899dde
taskset -c 36-38 timeout 1300 "$LT_PY" -B -m lt.temporal_shift --check
taskset -c 36-38 timeout 1300 "$LT_PY" -B -m unittest discover -s tests -p test_temporal_shift.py -v
```

已核对[导出配置](../configs/v7f-dev.json)，批次 `V7f.dev`，SHA-256 为 `94fb0d8039ae782a242595fbbbb9b796231658b9a6fd2868f56ff99622cb46fc`，与预检一致。沿用以上环境。GPU 后验收命令在准备时为 `unverified`。派发时由 worker 对 `temporal_shift` 或 `V7f-` 标签先调用 validate，再由 evaluate 使用 V5 的单进程重放路径。每个干预在 `temporal.json` 和 result 中留权重与分支摘要。

```bash
taskset -c 36-38 timeout 1300 "$LT_PY" -B -m lt.temporal_shift --write-configs
# 由 lt.dispatch 派发，四个新作业完整通过并登记后再运行以下两行
out="$LT_ROOT/scores/v7f-audit-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 36-38 timeout 1300 "$LT_PY" -B -m lt.temporal_shift --out "$out"
```

验收输出 `summary.json` 和 `effects.csv`。差值始终为 arm 减 base，二值指标的 before、after 为件数，delta 为比例差，up、down 为增加和减少件数，mismatch 为两者之和。三问越界件数用 all / valid 的 n−after，越界下降对应 valid 上升。可见三问为 visible / actual。menu 强制按候选分数选首个最高分，strict_attrs 要求去空后两项真值均单独第一。首符号分歧 first_id_mismatch 按三问任一 ID 不同的工件计，在同一子集的各指标重复列示。auc 直接给前后 AUROC，无逐件升降。判别规则见[预先约定](TEMPORAL-SHIFT.md#预先约定的判断)。

## 同一条训练轨迹的双向干预结果

**local-measurement**　[配对读数](../results/temporal_shift_effects.csv)按两组开发工件分别报告。E、L 是同一条轨迹第 144、192 步。内容投影始终取 L，LL、EL 的第一个字母表示分数投影来源。plus 给 LL 的每个待检视觉token 加同一个训练均值差 d，minus 从 EL 减去 d。没有重新训练或更换选点。

|特征|组|至少一问越界，LL / EL / plus / minus|可见三问全对，顺序同前|去空双属性|可见报警|正常误报|不可见误报|可见性 AUROC|
|---|---|---|---|---|---|---|---|---|
|v_peak|dev1|59 / 0 / 0 / 60|13 / 23 / 21 / 10|22 / 33 / 32 / 22|37 / 68 / 68 / 37|4 / 10 / 10 / 2|4 / 8 / 8 / 4|.736 / .845 / .842 / .737|
||dev2|49 / 0 / 0 / 54|8 / 14 / 15 / 5|16 / 26 / 28 / 15|47 / 69 / 70 / 42|7 / 11 / 12 / 8|12 / 18 / 17 / 8|.715 / .790 / .793 / .711|
|v_delta|dev1|0 / 0 / 0 / 0|17 / 22 / 22 / 18|28 / 29 / 29 / 31|63 / 67 / 72 / 60|6 / 13 / 13 / 4|8 / 10 / 13 / 6|.838 / .829 / .828 / .832|
||dev2|0 / 0 / 0 / 0|16 / 15 / 16 / 14|21 / 22 / 22 / 21|60 / 71 / 71 / 61|9 / 14 / 16 / 11|9 / 16 / 16 / 11|.798 / .785 / .788 / .798|

每组越界计 192 件，可见三问、去空双属性和可见报警计 96 件，正常和不可见各 48 件。越界不作正确拒绝。按同件配对重抽工件 2,000 次，95% 分位区间。以下每对数依次为 dev1、dev2。

- **v_peak。** 按[固定的判读条件](TEMPORAL-SHIFT.md)，越界和可见三问均双向重现。越界状态的两端原分歧为 59、49 件，加 d 后与 EL 分歧 0、0 件，减 d 后与 LL 分歧 13、15 件。三问全对状态的两端原分歧为 18、10 件，两方向分别缩至 2、1 件和 5、5 件。plus 相对 LL 改对 12、8 件且改错 4、1 件，minus 相对 EL 改对 4、0 件且改错 17、9 件。plus 的三问全对率变化区间为 [.000,.167]、[.021,.135]。三问中任一首符号仍与目标不同的工件，plus 为 12、13 件，minus 为 81、68 件。状态更接近不代表恢复相同的完整输出。
- **排序和属性也变了。** v_peak 的 plus 相对 LL，强制菜单三问从 13、8 件变成 21、15 件。去空双属性从 22、16 件变成 32、28 件，变化区间 [.010,.198]、[.031,.219]。AUROC 增 .105 [.041,.180]、.077 [.015,.140]。minus 相对 EL 的 AUROC 则减 .108 和 .079。因此该位移的影响超出答题格式，代价包括更多的两类误报。单个轨迹不证明此方向在其他初始化都成立。
- **反例 v_delta。** 两端都未出现越界。dev1 三问原分歧 9 件，正反干预与目标分歧分别 2、3 件。dev2 原分歧仅 3 件，plus 与目标仍差 3 件且没有净增，minus 反而比出发点更远。两组未同时满足双向条件。plus 相对 LL 的 AUROC 两组均降约 .010，区间均含零。与目标相比，三问任一首符号不同的工件分别为 plus 17、15 件和 minus 19、14 件。

四次新部署共 .11156 GPU·h。按[配置](../configs/v7f-dev.json)运行，使用 CPU 16–19、timeout 480 执行上述 `lt.temporal_shift --out`。520 项效应与摘要核对，包含两个开发组、两种特征、26 个指标与子集组合及五种对照。摘要保留版本、实做命令、模型干预来源与输出哈希。

- `$LT_ROOT/scores/v7f-audit-20261228T123601Z-88bfd4cc-d35b-475e-9bd9-a76a7439bead`，`2610f0a28921658ad0ab93677d24deecc3d767dfbd61ec3b050438faf7f1f9ac`。
