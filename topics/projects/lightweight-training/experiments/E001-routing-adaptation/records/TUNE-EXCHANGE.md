# V5 · 交换末段的两个投影分支

2026-12-28 · gpu41 · Tier 3。已知 [V3b](TUNE-DYNAMICS.md) 的后段更新和 [V4](TUNE-PATH-EVAL.md) 的原生端点，先约定交换读数，再做 CPU 预验。所有端点沿用冻结宿主、同一 A1、448² 双图、同一训练轨迹、quad 待检 64 个视觉token、正常参考 16 个视觉token、开发组单序 B4。没有训练或选新检查点。

## 待检解释

[Comparison.forward](../lt/evidence.py) 在固定的 `base.*` 之后并联两路残差。M 含 `down.weight/bias` 和 `up.weight/bias`，将各位置的八维异常分数特征经 128 维隐藏层投影至 3584 维，写入全部 64 个待检视觉token，输入不含显式坐标。C 含 `content_down.weight/bias` 和 `content_up.weight`，将 [quadrants.content](../lt/quadrants.py) 的 1280 维向量经 64 维隐藏层投影至 3584 维，固定掩码仅开放四处。v_peak 使用待检子块，v_delta 用它与最相似参考子块之差。交换时保持特征、锚点、参考、位置与归一化不变，不跨顺序或特征拼接。

以 V3 全池混排 v_peak 为主。V3 分窗扩容、V3 重复和 V2 原序扩容均保留，并且各做 v_peak 与 v_delta。后一组覆盖 V3b 中上投影梯度峰值更高的反例。每个路径早期 E 为 144 步、晚期 L 为 192 步。以下两个字母按 M、C 排列。EE 与 LL 复用 V4 已核验的同路径开发 Run，只新评 LE 与 EL。

- 固定早期内容时，晚期 M 的效应为 LE−EE，固定晚期内容时为 LL−EL。固定 M 的内容效应分别为 EL−EE 与 LL−LE。两路交互为 (LL−EL)−(LE−EE)。主读数用可见三问全对，另看报警 AUROC、去空两项唯一与均分、最小真值间隔、可见报警和两类误报。沿 V4 按开发组分别对同件与同产品配对重抽 2,000 次。
- workspace-inference。若换上晚期 M 后两个内容背景均下降，换回早期 M 后挽回，且幅度比单换内容大，两组方向一致，才支持端点损失主要落在 M。若只在晚期内容下下降，应保留两路共同变化的解释。换分支会改变搭配，单个拼接臂失败不足以证明哪路训练失效。即使换回挽回也无法单独归因于某一步梯度、优化器或训练样本。

## CPU 预验

[实现](../lt/tune_exchange.py) · [测试](../tests/test_tune_exchange.py)。以 `$LT_ROOT/scores/tune-path-full-20261228T063834Z-5dc2fc45-7c61-49e2-90a3-8f7607bbcc62/summary.json`（SHA-256 `ca7f432e33a5c67142b4b9a9c8491327d8c584805f44fb2d177a74dda5ea9b6b`）定位 EE 和 LL。读取同一父训练 Run 的两个检查点，核验登记、证据、文件、保存步数、曝光流和载入权重。按参数名选整支，拒绝新增、缺失参数和任何基座差异。重新核验原生预测的问题、支持、布局、位置与额外输入。V2 原序扩容的 LL 沿用旧版 learn.py，其他各臂当前版本。对照两版 `frozen_init`、`inputs`、`evaluate`，旧版没有新增的条件化、receiver 与 key_depth 等可选路径。本批都未开启这些路径，host.py、evidence.py 和 quadrants.py 版本相同。

local-measurement。8 条路径各自 4 个权重摘要不同，16 份原生权重及输入布局通过核验，所有路径共享同一冻结基座。以合成 FP32 向量测 Adapter 前向，固定 M 只换 C 时四个锚点外逐值不变，换 M 时锚点外有变化。四臂输出的差中差绝对值最大 4.77×10⁻⁷，符合残差相加。此项不涉及语言模型，不能推出 BF16 取整、解码或任务质量也具加性。

从 E001 目录执行。预验及七项单测已通过。单测包括 [learn.evaluate](../lt/learn.py) 的空输入调用、异常还原、上下文误用、权重漂移和配对差中差方向。

```bash
export CUDA_VISIBLE_DEVICES=''
source env.sh
export TMPDIR="$LT_ROOT/tmp"
out="$LT_ROOT/scores/tune-exchange-preflight-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
echo "$out"
log=$(mktemp "$TMPDIR/tune-exchange.XXXXXX")
trap 'test ! -d "$out" || mv "$log" "$out/audit.log"' EXIT
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m lt.tune_exchange --out "$out" 2>&1 | tee "$log"
sha256sum "$out"/*.json
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m unittest discover -s tests -p test_tune_exchange.py -v 2>&1 | tee "$out/tests.log"
```

预验目录 `$LT_ROOT/scores/tune-exchange-preflight-20261228T064337Z-16750140-773f-4f5a-962d-1348444035d3`，summary.json SHA-256 `d415560f599b9c3be5c765316641ab5bb7269b593a7ce391192a83b3b3cf48a8`。其中 `probes` 包含每个单元的完整权重与分支摘要，`runs` 列出原生评估。另以 V3 全池 v_peak 原生预测做评分自查，令 EL 复制 EE、LE 复制 LL，调用 `scores`。两组各 96 条对比的点估计与区间均符合预期，内容及交互为零，另三项复现 V4 的 `late_V3-mixed`，容差 1e−10。记录见 `native-control.log`（SHA-256 `44850031f151f207269aca59f2fd3dab9123e3d9536fc3ecd320cf34a0f103e8`）。此对照仅检查评分。

## 接入与正式评分

预验目录中的 `spec.json`（SHA-256 `09597f0793f3a9f4adf866f61267495e5dbaddfec729d70828605c4758b081cc`）为 16 个交叉作业的配置草案。每连续四个作业含该路径的两个特征各 LE、EL，依次为 V3 全池、V3 分窗扩容、V3 重复、V2 原序扩容。作业内 `init` 指向 M，`content_init` 指向 C，均锁定文件摘要。父 Run 为训练和双端点评估。每个作业独立进程，由 worker 在普通 eval 分支前按 `tune_exchange` 转入 [evaluate](../lt/tune_exchange.py)。在只读 no_grad 上下文构建冻结模型，仅在本次评估中临时替换 learn.frozen_init，限制同一配置、同一宿主、恰好一次加载。退出后检查还原和权重不变。保留 `exchange.json` 与通用评估产物。

下列命令为 `unverified`，待交叉评估通过并登记后运行。若只完成全池组，可附加 `--tags V3-mixed`。评分独立重建所有权重与布局核验，拒绝在单元缺失时估算交互。

```bash
source env.sh
out="$LT_ROOT/scores/tune-exchange-score-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 4-7 timeout 1300 "$LT_PY" -B -m lt.tune_exchange --out "$out" --score
```

`paired.csv` 内 EE、LE、EL、LL 为各指标均值。除间隔与 AUROC 外乘 n 得分子。每行 `contrast` 取 `native`（LL−EE）、`map_at_E`、`map_at_L`、`content_at_E`、`content_at_L` 或 `interaction`。正负方向按开头约定。两臂逐件指标报告 `up/down`，误报增加是退化，间隔或均分改善件数不能当成挽回件数。区间在每组和每个指标内按工件或产品配对重抽，四臂共用抽样，沿用 V4 种子，区间不覆盖训练随机性。

静态复核已对齐 [第一批](../configs/v5-1.json) 与 [第二批](../configs/v5-2.json) 的 common 和全部 16 份作业配置，分批前后按 label 对齐内容相同。[worker.main](../lt/worker.py) 已接入独立评估分支，learn.py 保持 SHA-256 `518fda65dc1d9a1c582ecda6d65587835ca7bbaefc401f87a4c8e64429088010`。

## 正式复算

2026-12-28 07:24 UTC，gpu41，local-measurement。16 个新增交换作业通过并登记，进程占卡合计 1,581.32 秒。重用 V4 两个原生端点，均在开发组原有工件上复查。第一次派发中四个 V3-fresh 作业缺退出回执，重试用 [V5.1r](../configs/v5-1r.json)。由旧证据清单复核，两次布局解压后完全一致，去掉 Run ID 差别后预测亦完全一致。原尝试不参与评分，成本在[探索树](../TREE.md)另计。

下表两组合并的分母均为 192 个可见工件。早晚端点为 144 和 192 步，第一字母是异常分数投影 M，第二字母是内容投影 C。最后两列是给定另一支早期或晚期时，单独把该支由早换晚造成的三问全对件数改变。开发组分别配对和重抽，表内相加不能替代两次分析。

|路径|附加特征|EE|LE|EL|LL|换 M，固定 C 早 / 晚|换 C，固定 M 早 / 晚|
|---|---|---:|---:|---:|---:|---:|---:|
|全池混排|v_peak|36|19|37|21|−17 / −16|+1 / +2|
|全池混排|v_delta|31|34|37|33|+3 / −4|+6 / −1|
|分窗扩容|v_peak|42|36|39|40|−6 / +1|−3 / +4|
|分窗扩容|v_delta|28|31|27|28|+3 / +1|−1 / −3|
|分窗重复|v_peak|40|39|34|32|−1 / −2|−6 / −7|
|分窗重复|v_delta|41|40|32|32|−1 / 0|−9 / −8|
|原序扩容|v_peak|44|42|34|39|−2 / +5|−10 / −3|
|原序扩容|v_delta|38|30|36|34|−8 / −2|−2 / +4|

- **主比较，全池混排 v_peak**。固定早期 C 后，M 更新使 dev1 有 1 件改对、12 件改错，dev2 有 2 件改对、8 件改错。按产品重抽，三问全对率差分别为 −11.46 个百分点（95% 区间 −18.75 至 −4.17）和 −6.25（−12.50 至 −1.04）。固定晚期 C 后为 −10.42（−18.75 至 −3.13）、−6.25（−11.46 至 −1.04），分别 4/14、2/8 件改对/改错。反向固定 M 时只换 C 的两个开发组差分别为 +1 / 0 或 +2 / 0 件。
- **召回与误报同时下降**。固定早期 C 后，dev1、dev2 可见召回分别净少 31、20 件，正常误报净少 3、7 件，不可见误报净少 6、8 件。同一视角的异常排序 AUROC 降 .131、.069，第二组区间包含零。去空双属性 55 → 42 /192。末段端点区别不能全部归于报警阈值。
- **反例**。分窗重复 v_delta 固定早期 M，换 C 后两组三问净少 2、7 件，后组有 1 件改对、8 件改错。换 M 只使两组合计少 1 件。分窗扩容 v_peak 和原序扩容 v_peak 在不同的 C 背景下，换 M 的净效应还出现符号变化。V4 所称两架构在此指两套附加特征输入，父网络均为 MLP-512，更新的分支参数均为 774,848。不可解释为两种预热网络的独立复现。

**workspace-inference**　只在全池混排 v_peak 上支持末段损失主要落在 M。交换不说明优化失败或哪一步产生问题。按 [V6](PROJECTION-DECAY.md) 将 M、C 的末段衰减正交分开，保留同状态恒定重放和 v_delta 对照。若单降 M 也使正常误报上升，须结合排序与同误报率召回判断。

复算执行上节完整 `--score` 命令。位置为 `$LT_ROOT/scores/tune-exchange-score-20261228T072430Z-da8a393e-3c37-4987-9219-3de234c50caf`，summary.json SHA-256 `3d8df5e97e2c46278e89b952fa7021efbaee3d6ba74507bac2d28bf9474724fd`。[汇总 216 条](../results/projection_exchange.csv)保留 paired.csv 中按产品重抽的所有三问、及全池混排的五项辅助指标，SHA-256 `709d4d938b49bcd3f0ff18aae7f2f6587b4290946d653b71f665b376a8718a09`，其余读数和工件重抽见原表。
