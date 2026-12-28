# V2 扩容与重复训练的工件配对读数

2026-12-28，gpu41，Tier 3 CPU。[实现](../lt/tune_audit.py)、[测试](../tests/test_tune_audit.py)、[配置](../configs/v2.json)、[训练分布](TUNE-EXTENSION.md)。本记录给出事前分层与 CPU 自查，尚未运行正式 V2 评分。

## 估计量

每个特征 map、v_peak、v_rolled、v_delta 各比较 fresh 减 repeat。固定同一 A1 第 96 步初值和 quad 路由，单张正常参考 16 个视觉token，待检 64 个视觉token。前者在 1,536 件上各学习一次，后者在原 384 件上各学习四次。均为 192 步，每步 8 件、每件 3 问。开发每图四问一次 B4，只用前 3 个单问计算本诊断。可选 V1 第 48 步作附录参照，单列在 `arm.csv`。本分析不据开发结果重选检查点或分层。

- `arm.csv` 的 `alarm` 是实际首选 Yes 比例。对可见件是召回，对正常、不可见件是误报。不可见件按追加训练池缺失该状态的四个产品 button_battery、end_cap、pcb、zipper 划为 `gap`，其余为 `other`。这四种产品在原 tune 各有四件不可见样本。不可见指标的正差表示误报增加。
- 属性仅在每组固定 96 件可见图上读数，不用各臂报警集合筛选。`first` 计真实首选，非法字母按未命中。另去掉无缺陷项，`strict` 仅给唯一最高真值计 1 分，`split` 在 k 个等高最大项间各分 1/k。联合 `joint` 为同图类型和象限的两项得分乘积，等价于在两列并列具体项的笛卡尔积上均分。该统计不使用绑定题的缩减菜单。
- `paired.csv` 的 `repeat`、`fresh` 是工件得分之和，`delta` 是平均得分之差，`up`、`down` 为得分升降件数。均分可产生小数，不能把件数之差当成净分。按工件配对重抽，调用 [score.bootstrap](../lt/score.py)，默认 seed 20261228 加分层序号，2,000 次重抽，报告百分位 95% 区间。
- `heterogeneity.csv` 对每个特征计算两个互斥分层上的配对差之差，方向为 target 减 base。以不同种子分别重抽两层工件，臂间仍按同件配对。比较四产品与其余产品的不可见误报增量、两期众数均错与至少一期正确的可见件得分增量，以及新增已见、仍未见分别对原已见的增量。空层不报点估计，少于两件不报区间。多指标多分层均供探索，区间不含训练随机性，不能解释为控制产品后的因果效应。

## 固定分层及分母

用 warm 加原 tune 和 warm 加完整 tune_plus_1536 分别定义早期与扩容后的曝光。每个工件只计一次，重复学习不增加已见组合。用 [exposure_audit.prior](../lt/exposure_audit.py) 按产品机位统计可见件的真实类型、象限及联合类型与象限众数。两期均至少有两件且众数均唯一才纳入先验对照。`both_wrong` 为两期都错，`same_wrong` 再限两期猜测一致，`other_unique` 为至少一期正确。联合众数按真实联合频率独立统计，允许两项边际众数和联合众数不同。已见分层按训练中是否出现过完整产品 × 机位 × 类型 × 象限组合判断，无需众数唯一。各臂共享相同集合，`gid_sha256` 标明工件集合摘要。

| local-measurement · 分层 | dev1 | dev2 |
|---|---:|---:|
| 不可见 gap / other | 9 / 39 | 7 / 41 |
| 类型 both_wrong / same_wrong / other_unique | 36 / 34 / 25 | 29 / 26 / 15 |
| 象限 both_wrong / same_wrong / other_unique | 39 / 37 / 24 | 34 / 28 / 31 |
| 联合 both_wrong / same_wrong / other_unique | 22 / 20 / 2 | 23 / 23 / 4 |
| joint_old / joint_added / joint_never | 46 / 15 / 35 | 34 / 23 / 39 |

联合众数对照的 other_unique 只有 2 和 4 件，误报 gap 也只有 9 和 7 件。优先看原始分子和配对转移。纠正训练众数仍可能依赖背景、题面或其他产品线索，需另查[同题异真值对照](SWAP-PANEL.md)。

## 运行与证据

从 E001 目录执行。下列正式命令为 **unverified**。`eval_runs` 为八个已通过的 V2 开发 Run 绝对目录组成的 Bash 数组，顺序不限。可选 `--v1` 接四个对应特征的 V1 开发 Run。每组独立输出，原目录已存在会拒绝覆盖。

```bash
source env.sh
for dev in dev1 dev2; do
    timeout 300 taskset -c 8-11 "$LT_PY" -B -m lt.tune_audit \
        --dev "$dev" --runs "${eval_runs[@]}" --bootstrap 2000 --seed 20261228 \
        --out "$LT_ROOT/scores/tune-audit-$dev-$(date -u +%Y%m%dT%H%M%SZ)"
done
```

核验训练与评估 Run 状态、源码索引与配置摘要、清单锁、每件训练轮次和支持、题序、末步检查点及权重、预测身份与布局。跨臂对齐原视觉特征、来源、位置摘要，相同特征还要额外输入摘要一致。评分快照需 `__init__.py`、`score.py`、`score_io.py`、`exposure_audit.py`、`tune_audit.py`。`summary.json` 提供 `panel.groups`、`arms[].greedy_conflicts`、`outputs` 和命令。数据接口为 `datasets(root, dev)`、`load_arm(root, path, dev, train, rows, qs, v1=False)` 和 `score(rows, old, final, arms, draws, seed)`。

自查归档 `$LT_ROOT/scores/tune-audit-cpu-20261227T235709Z/`。通过 `timeout 120 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_tune_audit.py -v` 的六项测试见 `test-final.log`，包含合成八臂、空层、并列、轮次篡改和真实锁定分母。`validate-input.log` 以 `$LT_ROOT/logs/v1-dev.log` 中四个对应特征的 V1 完成 Run 自身对自身，按两组开发清单分别核验，272 项配对差与 112 项分层差均为零。原始 `validate.log` SHA-256 为 `995b63111089917a11b604eea0bc7dfd677f55475be6cd2b7ceb11a298dee8ef`。该检查未接触 V2 预测或未开放面板。

## V2 的首 48 步

2026-12-28 · gpu41，local-measurement。V1 原版、V2 重复与 V2 扩容的 12 份成功训练 Run 分四组等值核验。[程序](../lt/tune_prefix.py)逐项检查首批 384 件的题序、图像与视觉token 记录、逐问损失、48 次更新的学习率与梯度统计，以及第 0 和第 48 步的完整模型、优化器和调度器状态。每种特征内三份完全相同，V2 的差异从第 49 步开始。早期更新的梯度只检查记录的范数，没有保存完整梯度向量。[摘要索引](../results/tune_prefix.csv) SHA-256 `cd60bfbd2b67c27909af123b3dc387e2f12ae8bd2ef7714ac782436ea2fa3d19`。实验目录运行 `source env.sh` 后 `timeout 240 taskset -c 20-23 "$LT_PY" -B -m lt.tune_prefix | cmp - results/tune_prefix.csv`。完整曝光比较仍需对照保持不变的开发组和先验分层。

## V2 正式结果

2026-12-28 · gpu41 · local-measurement。[分臂汇总](../results/tune_extension.csv) · [并列](../results/tune_ties.csv) · [同件增减](../results/tune_paired.csv) · [分层差](../results/tune_heterogeneity.csv)。两份独立复验均含 V1 四个端点与 V2 八个端点，各有 272 组同件差。使用上节命令，dev1 为 CPU 20–23，dev2 为 4–7，超时 1,450 秒，目录及 summary.json SHA-256 为

- `$LT_ROOT/scores/tune-audit-dev1-20261228T032504Z-acb52728-d334-4886-b822-b3aa48b0f737`，`0c6416e73506bbe40279cff6b10ea4450298c298e6ba9405781ed701d755630e`
- `$LT_ROOT/scores/tune-audit-dev2-20261228T032504Z-d4185b55-a98e-4d80-b7e5-cacb00d790f5`，`7e2fb0445d98a1c393fa591bbfad87cf5c1cf1a00f8fadeef18acdb69ba9e940`

下表为原 384 件重复四次 → 1,536 件各一次。均为 192 步、64 个 quad 待检视觉token、首张正常支持 16 个，预算和监督量相同。可见共 192 件，正常与不可见各 96 件。两项唯一指去空后类型与定位都独占最高分。AUROC 用两类阴性合并，dev1、dev2 各自计算。开发题单序 B4。

|信号|实际三问全对|两项唯一|可见报警|正常误报|不可见误报|AUROC dev1 / dev2|
|---|---:|---:|---:|---:|---:|---:|
|map|38→27|56→48|132→117|24→12|23→16|.829→.822 / .757→.791|
|v_peak|51→39|60→56|128→122|18→14|28→20|.815→.834 / .757→.802|
|v_rolled|37→23|46→51|122→110|16→7|24→11|.811→.813 / .727→.776|
|v_delta|39→34|49→55|111→136|13→22|15→31|.810→.838 / .758→.782|

- **样本扩大并没有带来一致的三问收益。** v_peak 与错位 v_rolled 的三问差在两类曝光下为 +14、+16 件，去空唯一差则由 +14 变为 +5 件。v_peak 在相同开发组的 V1 第 48 步为 26 件三问全对。比较 51 对 26 同时改变了训练长度与重复曝光，不能单独归因于工件多样性。
- **报警方向有例外。** v_delta 相对重复训练在 dev1、dev2 的不可见误报分别多 6、10 件，另三种输入都下降。新增训练区缺失不可见状态的四产品只解释了两组各 2 件净增，其余产品也在增加。v_delta 在新增覆盖的产品 × 机位 × 类型 × 位置组合上，实际定位分别从 3→5 /15 和 7→12 /23。对比原已见组合，差中差为 +22.0 和 +27.6 个百分点。去空唯一定位的相同差中差为 −8.8、+18.9，两个区间均跨零。现有证据不能把实际定位增益归给新组合的方位学习。
- **决定。** [V3](../configs/v3.json)在 384 件窗口内随机化顺序，重复与扩容首段相同，map、v_peak、v_delta 各成对。后两种另加全池混排。各窗口与全池仍保留四件组，每步正常、可见、不可见 2∶4∶2。只在相同输入总数和终点做主比较。[AV2 开发](../configs/av2-dev.json)与[校准](../configs/av2-cal.json)对照双序和正常报警目标。若异常排序比字母回答稳定，继续区分图像可分性和无缺陷选项倾向。

## V3 换序与全池混排

2026-12-28 · gpu41 · local-measurement。[核验程序](../lt/tune_order.py)与[14 份轨迹](../results/tune_order_train.csv)核对每张图路由及适配前内容、初态、各自重复与扩容的 48 步前缀。V2 与 V3 同一特征同一批工件的原始输入一致。全池混排与分窗扩容使用相同 1,536 件，首段集合不同。[两组质量](../results/tune_order_quality.csv)与[并列](../results/tune_order_quality_ties.csv)按原序开发 B4。下表三问与去空双属性唯一均限 192 个可见件，两种误报各为 96 件。AUROC 按开发组分开用两类阴性。

|特征|训练|三问全对|双属性唯一|正常误报|不可见误报|AUROC dev1 / dev2|
|---|---|---:|---:|---:|---:|---:|
|map|V3 重复 / 分窗扩容|32 / 22|56 / 53|14 / 10|19 / 13|.813 .775 / .817 .771|
|v_peak|V3 重复 / 分窗扩容|32 / 40|47 / 58|9 / 11|14 / 14|.813 .766 / .843 .811|
|v_delta|V3 重复 / 分窗扩容|32 / 28|45 / 54|13 / 12|13 / 15|.779 .689 / .823 .791|
|v_peak|全池混排|21|38|11|16|.736 / .715|
|v_delta|全池混排|33|49|15|17|.838 / .798|

- v_peak 原序 V2 三问重复 51、扩容 39；换序后 32、40。保持重复曝光，换序两组分别改对 2、2 件，改错 9、14 件。换序后扩容相对重复 dev1 改对与改错各 5 件，dev2 改对 10、改错 2 件，不能把一个顺序下重复训练的高值推广为小样本更优。
- v_peak 全池混排相对分窗扩容三问在 dev1 改对 5、改错 14，dev2 改对 1、改错 11。AUROC 分别变化 −10.72 点（区间 −17.87 至 −4.28）与 −9.52 点（−15.63 至 −3.77）。v_delta 则为 +1.51、+.74，区间均跨零。净变化有明显特征依赖。仅一组顺序和初始化，暂不区分数据排序规律、训练不稳定性与偶然的末段效应。
- **V4 事先约定**。先看相同步数的全池减分窗，再比较 v_peak 和 v_delta 的上述差值。两组分别保留可见三问同件得失、AUROC、去空严格唯一与实际误报。比较 48、96、144 和 192 步，追查 144→192 同件变化。192 直接复用。V2 第 48 步复用已验收 V1，V3 重复与分窗共用前缀。其他中间步见 [V2 峰值](../configs/v4-v2-peak.json)、[V2 差分](../configs/v4-v2-delta.json)、[V3 峰值](../configs/v4-v3-peak.json)、[V3 差分](../configs/v4-v3-delta.json)。中途进度仅用于定位变化，全部曝光终点才排除工件集合不同。
