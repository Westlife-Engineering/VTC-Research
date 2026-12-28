# J4 独立 CPU 审计

2026-12-28 · gpu41 Tier 3 · [训练假设](ATTRIBUTE-CHANGE.md) · [题单](ATTRIBUTE-PAIRS.md) · [审计器](../lt/attribute_change_audit.py) · [预验](../tests/test_attribute_change_audit.py)。本记录给出预验和否决条件，未读取 J4 训练或部署结果。

## 训练验收

- 只接受完整且登记为 passed 的 16 份训练，或 32 份部署及其训练父项。核对登记卡、源快照、环境、请求、退出、配置、结果与证据哈希。训练版本 `374c026a8798e7f56c6a0e14328945fe1bf5774f8d581ba02354d87d858d37c4`，两份配置和清单的 SHA-256 见脚本常量。首版只留 CE 和可见对具体候选，无法逐问恢复完整菜单损失。训练前补入三问原始候选分数及六组探测梯度摘要，审计拒收少字段版本。
- 独立从 A2-original 第 192 步、种子 42 重建初态。核 0、24、48 步权重，冻结基座始终逐值相同，要求后两份中所有可训练张量均与初态不同。验证 AdamW 参数组、学习率、无衰减、矩张量形状及步数。map 和 ctx_peak 分别更新 463,488 和 774,848 个参数。
- 每臂核对 384 个互异工件、96 个四件组、1,152 问与父题号、每件首张正常参考、输入长度与 M-RoPE。锁定每张待检图 wide 64 个视觉token 和首张参考图池化 16 个视觉token，重读冻结缓存核对所选向量、参考池化和排名。CPU 重算与已记分数、截点倒置的容许绝对差各为 10⁻⁵。跨臂实际选点须完全相同。同特征额外向量摘要、首批零残差输出和全部首批候选分别核对。
- 第 1–3 批探测固定初态。按每项及任务梯度范数的中位数重算五个独立权重，检查同特征各臂梯度摘要、范数、余弦及代价一致。第一批探测对照首次更新前的损失。CPU 不重跑 7B 反向，无法从摘要恢复梯度，检查点之间未保存的逐次权重变化也无法逐值复算。
- 每批从完整候选按 FP64 重算 24 问的 CE 并逐问核对。两组各用前两件，去空、逐件去均值、共同 RMS 下限 .25，独立复算五项及加权目标，绝对容差 2×10⁻⁶，相对容差 10⁻⁶。`training.csv` 每臂 48 行，T 和 L 的 r、s 分别记录变化项、不变项的截断前 RMS。`summary.json` 收录触发下限次数、来源、检查点、探测与缓存摘要。

## 部署判读

**workspace-inference**。先分别看两种投影内的 change 减 point、change_keep 减 change，再看 point_keep 减 point、keep 减 task。原始尺度与归一化对照在 `effects.csv`。两种投影容量不同，跨投影差值不能单独归于损失。

- `primary.csv` 仅收 O5 的 95 个同象限异类型对与 72 个同类型异象限对。按产品、机位和同一首支持配对。changed 与 kept 分别要求变化和不变属性都在两件、两序答对，eight 要求全部八答正确。actual 按实际首符号，strict 在去空候选中要求真值唯一最高。无效首符号记错，实际报警只计 Yes。
- `edges.csv` 保存每对端点及各臂结果。原始双差按每序第一件的 a−b 加第二件的 b−a，归一化双差按每序用该对变化项的共同尺度相除，再对两序求均值。保持项另列两序同答、两序均同答且答错及归一化偏好差。保持项真值相同，交换真值的双差恒零。
- `effects.csv` 包含 O5 逐件两序报警，以及 B4 原题 dev1、dev2 和合并 384 件的可见三问全对、实际双属性、去空唯一双属性、正常与不可见误报。wrong_alarm 取阴性实际答 Yes，all 行以全体工件为分母。B4 的第四问单列，三问全对不含第四问。两类评估重用工件，分母独立解释。
- 单臂 estimate 为均值，差值按前项减后项，二元项 up/down 分别计 0→1、1→0，报警增加为正。保留产品数、独立端点数、最大复用度。对符合条件的产品整体有放回抽样 2,000 次，同次抽样各臂成对，保留每个产品全部工件或边。lo/hi 取 2.5% 和 97.5% 分位。区间不覆盖训练种子、多重探索、开发复用或跨产品外推。

## 重放

在 E001 目录执行。先做独立预验，使用合成分数、已登记起点、训练缓存及已经开放的题单。正式命令为 unverified。`TRAIN` 为 16 份登记训练绝对目录的 Bash 数组，`RUNS` 为 32 份登记部署绝对目录的数组，顺序任意。输出目录须为 scores 的新子目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
J4_AUDIT_TEST=1 timeout 1450 taskset -c 16-19 "$LT_PY" -B -m unittest discover -s tests -p test_attribute_change_audit.py -v
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m lt.attribute_change_audit --train "${TRAIN[@]}" --out "$LT_ROOT/scores/j4-train-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 16-19 "$LT_PY" -B -m lt.attribute_change_audit --runs "${RUNS[@]}" --out "$LT_ROOT/scores/j4-audit-$(cat /proc/sys/kernel/random/uuid)" --bootstrap 2000 --seed 20261228
```

## CPU 预验结果

**local-measurement** · 2026-12-28。首次运行的双差测试构造样本时漏写 vis，补齐后按上节全量重跑，8 项通过，耗时 36.642 秒。全 384 件清单与生产请求流一致，48 批合成分数均重算通过，改写阴性菜单分数或可见对不变项均被拒。训练缓存合并摘要 `720a37a4e2cf4cd02196674b857295915998ac7f0d4a5ba4a8cd2ef769a00e0c`。CPU 生成再回读的布局无逆序或分数偏差，尚未对照 GPU 实际布局。训练和已开开发题的工件、视图、图像文件摘要连首支持均无交集。合成部署输出 96 条主要比较、9,900 条总表行和 2,672 条逐臂图对记录。以上只验证计算与结构，不能解释任务质量。

预验日志 `$LT_ROOT/scores/j4-audit-preflight-FozdNIgL/tests.log`，SHA-256 `445884ffc31ceeb17fbb4f707a5263bb233afc79a0df625c38e968139a3b2692`。审计器与测试文件 SHA-256 分别为 `9e39ad9b22c652845a71d32240f69e4799cc1e0e99edfcf0541a1cd28d65ac78`、`7cdfc634e10ae769a6c556b59176de65410a78011b37c55f347d1b5568883be6`。
