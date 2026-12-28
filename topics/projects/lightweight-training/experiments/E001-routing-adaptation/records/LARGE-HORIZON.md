# DScale5c · 按两个网络和三个后缀的平均损失选择共同更新数

2026-12-28 10:47 UTC · GPU41 · Tier 3 · workspace-inference。已知[DScale5 选步组曲线](LARGE-RESULTS.md)和 DScale3 结果，DScale5 新的复查尚未运行。作为第 1,056、1,152 步等量对照及各自选择之外的**探索性新比较**，单独冻结共同训练长度。DScale5 原预案和收据不动。无论结果如何，不再回头修改学习率或选择检查点。这个问题是看到选步曲线后提出，不能用复查读数重新定义它。

1. 对每个时点 672、768、864、960、1,056、1,152，将已核验的选步组平均三问候选 CE 在两个网络和三个后缀上等权平均，每时点六项。第 672 步每个架构只有一个物理端点。选平均最低点，同分取早。已知结果依次为 .99099、.99595、.93028、.89312、.93042、.91988，共同选择为 960。两个网络分开平均也选 960。
2. 复用两臂各自选出的四个 960 步换机位与新增正常件权重，在同一步给两个网络补上原图重放。只允许新增两次独立的 B3 复查，不能把它们当成重放各自的最佳，也不把复用端点当成新增工件。完全沿用[原预案](LARGE-EVAL.md)中 576 个复查工件、正常参考、题面、宿主、路由顺序、评分和版本。每臂从同网络的同一 672 步父项追加 288 步，累计 7,680 件次、23,040 个单问，正常参考 16、待检 64 个视觉token。
3. 主比较是同件换机位减原图重放的复查全体 CE。两网络分开，另列 Transformer-320 减 MLP-512 的变化。辅看追加新正常件相对换机位、可见三问、召回、两类误报、去空双属性和分字段 CE。保留原 24 个产品整组配对重抽、种子 20261228、2,000 次、95% 分位区间。共享选择仍然受选步数据影响，仅限一次初始化与多次复用的开发数据。

## 复算与核对

2026-12-28 · gpu41 · Tier 3 · local-measurement。以上三条原文冻结在 `$LT_ROOT/scores/dscale5c-prereg/LARGE-HORIZON.md`，SHA-256 为 `5c5515d32cd3cf26dd0f54d06270766a667b231c493e1cfa1eb6d65f37ce5b11`。本节追加在冻结内容之后。[准入代码](../lt/horizon_probe.py)同时核对冻结原件和本文前缀。

- 输入位于 `$LT_ROOT/scores/`。DScale5 目录 `dscale5-select-20261228T104352Z-gpu41-914041a4-a68f-4a46-9d1d-f48107df2f8e` 的 `summary.json` SHA-256 为 `f76b6b89df7a2fc49040f759c937bf3603c8ce4c6644c7b897a446132c3993df`。DScale3 目录 `dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c` 对应 `a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830`。
- 从 `large_choices.json` 的 `grid` 按原精度复算。960 步三个后缀均值在 MLP-512 为 0.882844，Transformer-320 为 0.903391，两者平均 0.893117。两个 replay 各自最低点均为 1,152 步。按 `branches.json` 的 `evidence.prefixes["960"]` 核对，replay、camera、newnormal 分别涉及 5,376、5,376、5,952 个待检工件，去重待检图分别为 5,376、7,680、7,680 张。六个端点的文件和模型摘要均已对上。
- [评分器](../lt/large_horizon.py)单独导出两项 replay，沿用 DScale5 的父训练检查与 B3 前向。临时目录导出的配置 SHA-256 为 `456c2455f76cbf8ecf7031cceb2170128566d410d3da214b4683abc7dc10db9d`。[五项合成测试](../tests/test_large_horizon.py)通过，覆盖共同选步与同分规则、准入、模拟 B3、配对差和原复查收据错配。临时核查日志在 `$LT_ROOT/tmp/horizon-tools.QqZbZBzn/`，`tests.log` 摘要为 `79279dfa63c67b1800ebc2f42919ad4264d09b6d3d3b4e4ec103f199125c2a87`，`admission.log` 为 `fb487358a0f5a701eb78f1b263598ee1f083d5ff7d7ab8c3cda033de1edf4650`。这一步仅检查代码、收据和权重，未读新复查预测。

在实验目录执行。配置导出仅首次使用，已有同名文件会拒写。下列正式导出和评分命令在本节写入时均为 `unverified`，需分阶段执行。两项新增作业完成并登记、DScale5 原复查验收后，指定其目录 `D5_CHECK`、已验收的 `summary.json` 摘要 `SHA`，以及 `$LT_ROOT/scores/` 下未使用的绝对路径 `NEW_PATH`。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m unittest discover -s tests -p 'test_large_horizon.py' -v
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m lt.large_horizon --write-configs
# 独立调度 configs/horizon-recheck.json 中的两项作业并验收后再评分
timeout 1400 taskset -c 40-41 "$LT_PY" -B -m lt.large_horizon \
    --out "$NEW_PATH" --recheck "$D5_CHECK" --recheck-sha "$SHA"
```

原复查的来源、成本、指标和配对表逐字节复算一致后，才合并四个复用端点与两个独立重放端点。新表 `curve.csv` 记录选步均值，`sources.csv` 的 `reused` 标识原复查复用，`metrics.csv` 列六个端点，`comparisons.csv` 按同一工件配对。先读 `camera_minus_replay / ce / all`，负值表示换机位损失更低。`interaction` 是 Transformer-320 的差减 MLP-512 的差。可见工件的 `singles` 表示三问均对，`joint_strict` 表示去空后类型和方位均严格胜出。`vis_alarm` 在可见、正常、不可见工件上分别给召回与两类误报，`up/down` 为从 0 到 1 和从 1 到 0 的工件数。各区间按同一批产品权重在对应分母内归一化，固定 960 步，不在重抽中重新选步。
