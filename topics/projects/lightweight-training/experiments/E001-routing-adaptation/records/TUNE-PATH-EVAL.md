# V4 · 配对核查专项训练的质量曲线

2026-12-28 · gpu41 Tier 3 CPU。[事先比较](TUNE-AUDIT.md)和 [V3b](TUNE-DYNAMICS.md) 已知端点与训练轨迹。本记录在读取中间开发结果前锁定读数。V4 只在已用开发组内定位变化，禁止据此重选评估终点。

- V2 原序扩容、原序重复，V3 分窗扩容、分窗重复、全池混排，各取 v_peak 和 v_delta，步数 48、96、144、192。每步 8 件，首张正常参考 16 个视觉token，quad 待检 64 个视觉token。单序 B4，首选答案，所有可见件三问全对为主，另报可见报警、正常和不可见误报、报警 AUROC、去空两项唯一与均分、两项真值间隔较小值。两类误报分列，AUROC 用全部阴性和 Yes 减 No 的 logit，平分算半。
- 两开发组分别计算全池减分窗扩容，再取 v_peak 的差减 v_delta 的差。同一批同时看 V3 减 V2 的扩容、重复，及两版各自的扩容减重复。各路径比较 192 减 144，并看主交互差的末段变化。逐工件升降有利方向依指标而异，误报增加代表退化。报告 2,000 次工件配对百分位 95% 区间和整类产品有放回重抽的敏感性。后者每次保留产品的全部合格件，仍按件加权。每一指标的所有臂、步共用同一次抽样。AUROC 不计缺任一类的抽样。区间不覆盖训练顺序的随机性。
- V1 第 48 步复用为 V2 两个前缀，V3 分窗扩容第 48 步也供该版重复臂复用。192 步复用已验收端点。以训练索引、前缀核验表和落盘权重核对别名。正式模式需 36 份独立开发 Run，生成每组 40 个逻辑读数。预验只用 12 份旧 Run，不解读缺步曲线。中间步的全池与分窗看到的训练集合不同，差异只可用于确定时点。

## 证据与命令

[复算程序](../lt/tune_path_eval.py) · [测试](../tests/test_tune_path_eval.py) · [V1 前缀](../results/tune_prefix.csv) · [V2 和 V3 训练索引](../results/tune_order_train.csv) · [V4 原序峰值](../configs/v4-v2-peak.json) · [原序差分](../configs/v4-v2-delta.json) · [换序峰值](../configs/v4-v3-peak.json) · [换序差分](../configs/v4-v3-delta.json)。

以 [lt.records.labels](../lt/records.py) 定位成功评估，核验本地登记及证据、训练检查点字节摘要、保存时的模型摘要、实际载入权重、清单和问题、布局与额外输入。拒绝同名多份成功结果。工件、提示、题序、答案与布局按 [tune_audit](../lt/tune_audit.py) 和 [score_io](../lt/score_io.py) 约定。对照 [已发布端点汇总](../results/tune_order_quality.csv)和[并列分数](../results/tune_order_quality_ties.csv)逐项复验。每臂、每开发组核对八项，AUROC 容许汇总表末位舍入，其他分数容差 1e−10 或件数相等。

从 E001 目录预验及运行测试，使用 `env.sh` 的 Python 和线程限制，CUDA 不可见，临时文件在实验盘。已执行命令如下。

```bash
export CUDA_VISIBLE_DEVICES=''
source env.sh
export TMPDIR="$LT_ROOT/tmp"
out="$LT_ROOT/scores/tune-path-preflight-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
echo "$out"
log=$(mktemp "$TMPDIR/tune-path.XXXXXX")
trap 'test ! -d "$out" || mv "$log" "$out/audit.log"' EXIT
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m lt.tune_path_eval --out "$out" --preflight 2>&1 | tee "$log"
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m unittest discover -s tests -p test_tune_path_eval.py -v 2>&1 | tee "$out/tests.log"
```

local-measurement。四项测试通过，覆盖 24 个配置映射、重复工件拒绝、三阶交互、并列与实际首选、四十臂模拟曲线及两种配对重抽。预验输出 `$LT_ROOT/scores/tune-path-preflight-20261228T061542Z-07e48090-e220-431b-b5a0-f5ff68cb2052`，summary.json SHA-256 `95197afc0a6bde8fca79c5facaeb62c206e1f3d429500d213159f4ebd96e7740`。复验 12 个已登记评估 Run，160 个端点读数相符。两种重抽均为 2,000 次，dev1 / dev2 种子分别为 20261228 / 20261229。产品各 24 类。

|192 步全池减分窗的特征交互|估计|工件 95% 区间|产品 95% 区间|
|---|---:|---:|---:|
|dev1 可见三问全对|−.094|[−.198, .010]|[−.198, .011]|
|dev2 可见三问全对|−.156|[−.260, −.073]|[−.250, −.063]|
|dev1 报警 AUROC|−.122|[−.198, −.051]|[−.195, −.051]|
|dev2 报警 AUROC|−.103|[−.172, −.035]|[−.180, −.032]|

workspace-inference。全池混排下 v_peak 相对 v_delta 的报警排序损失在两个面板和两种重抽下方向一致，三问全对在 dev1 的不确定性更大。两个开发组共享训练结果和产品类别，不能当成独立训练复验。

## 正式读数

以下命令为 `unverified`，等待全部 V4 评估登记。若缺步或摘要冲突，先保留日志，再用新目录重验。

```bash
export CUDA_VISIBLE_DEVICES=''
source env.sh
export TMPDIR="$LT_ROOT/tmp"
out="$LT_ROOT/scores/tune-path-full-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
echo "$out"
log=$(mktemp "$TMPDIR/tune-path.XXXXXX")
trap 'test ! -d "$out" || mv "$log" "$out/audit.log"' EXIT
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m lt.tune_path_eval --out "$out" 2>&1 | tee "$log"
```

`arm.csv` 每行含组、指标、样本数、重抽单位、簇数、有效次数、路径、特征、步数、均值和区间。除间隔及 AUROC 外附合计。`paired.csv` 中 `delta` 为均值差，`up/down` 为升降件数，只用于逐件可拆的两臂比较。均分、间隔和误报的升降不能直接解释成三问救回或丢失。工件和产品重抽行共享点估计。预计分别为 1,280、2,272 行，不含表头。

|contrast|方向|
|---|---|
|pool|全池减分窗扩容|
|fresh_order / repeat_order|扩容 / 重复各自 V3 减 V2|
|v2_exposure / v3_exposure|同一版本扩容减重复|
|late_路径|同一路径第 192 步减第 144 步|
|late_pool|第 192 步的 pool 特征交互减第 144 步的同一交互|

`feature=interaction` 均为 v_peak 差减 v_delta 差。主指标筛 `metric=singles`，报警排序筛 `auc`，其余是 `visible_alarm`、`normal_alarm`、`invisible_alarm`、`strict`、`split` 和 `margin`。按 `unit=group_id` 读工件结果，`category` 读产品敏感性。摘要中 `arms[].keys` 保留复用映射，`outputs` 记录数据表摘要。

## 正式复算

**local-measurement** · gpu41。24 个新增检查点答题作业全部登记通过，联用原有 12 个不同作业，共 36 个作业覆盖 40 格。两架构各有两对同前缀的训练路径共享 48 步输出。端点 160 项及布局核验通过。按上述环境执行 `taskset -c 4-7 timeout 1300 "$LT_PY" -B -m lt.tune_path_eval --out "$out"`。out 为 `/home/zengzx/vtc-runs/lightweight-training/E001-routing-adaptation/scores/tune-path-full-20261228T063834Z-5dc2fc45-7c61-49e2-90a3-8f7607bbcc62`，summary.json SHA-256 为 `ca7f432e33a5c67142b4b9a9c8491327d8c584805f44fb2d177a74dda5ea9b6b`。两种重抽单位的全表在其旁。[产品重抽的三项主要读数](../results/tune_path.csv)与[全池、末段及其交互](../results/tune_path_contrasts.csv)按原摘要抽取。

下表为两组相加，分母各 192 件可见，每列按 48、96、144、192 步排列。区间留在分组结果中，同一工件在不同训练步数重复测量。

| 训练顺序 | 附加输入 | 三问全对 | 去空严格双属性 |
|---|---|---|---|
| V3 分窗扩容 | v_peak | 25、34、42、40 | 47、55、60、58 |
| V3 全池混排 | v_peak | 29、42、36、21 | 52、55、55、38 |
| V3 分窗重复 | v_peak | 25、35、40、32 | 47、45、50、47 |
| V3 分窗扩容 | v_delta | 25、28、28、28 | 49、48、49、54 |
| V3 全池混排 | v_delta | 28、34、31、33 | 51、51、46、49 |
| V3 分窗重复 | v_delta | 25、24、41、32 | 49、49、49、45 |

- 全池混排 v_peak 在末段 dev1 三问 2 件改对、11 件改错，−9.38 个百分点，24 产品重抽区间 −16.67 至 −3.13。dev2 为 2 件改对、8 件改错，−6.25 个百分点，区间 −13.54 至 −1.04。去空严格双属性分别 6/15、7/15 件改对/改错，真值较弱属性的平均间隔各缩小 .764 和 .392。末段可见报警从两组各 70 件减至 37 和 47。合计正常误报 22→11，不可见误报 32→16。报警减少与属性退化同时存在。AUROC 两组分别下降 .096 与 .068，后者区间含零。
- 全池减分窗的三问差，v_peak 依次为 +4、+8、−6、−19 件，v_delta 为 +3、+6、+3、+5 件。两差相减在末段继续下降，分组变化为 −1、−14 件。按产品重抽的百分点评估，dev1 区间 −14.58 至 +10.42，dev2 为 −25.00 至 −5.21。末段变化在两组间有异质性，不能把全部差异归因于最后一段。

**workspace-inference**　前期全池混排的 v_peak 没有始终落后。末段的异常与 [V3b](TUNE-DYNAMICS.md) 所见投影更新放大同期，仍可能是相互适配、数据构成、阈值与内容变化共同造成。下一步用同一训练路径 144/192 步交换投影和其余部分，保留原端点。此处不把开发组事后峰值充作验证选择。
