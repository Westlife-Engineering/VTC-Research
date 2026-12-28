# A10d · 来自空项的压低量增加后，稀有类型的相对名次是否下降？

2026-12-28 · gpu41 · Tier 3 仅 CPU。已知 [A10c 训练诊断](GRADIENT-SEMANTIC.md)和原 A6 探索。以下比较在本轮 A10 GPU 评测前登记。它是训练发现引出的次级检验，不改变 [A10 原主比较](NULL-GRADIENT-EVAL.md)或[选步与复查准入](GRADIENT-CHOICE.md)。

## 事前方案（workspace-inference）

1. 固定 **384 步**，MLP-512 和 Transformer-320 分开。主比较 negative 减各自原 CE，matched_negative 减原 CE 作敏感性。固定训练可见真值次数最少的两类 YW 异物（15/1,536）和 BX 变形（29/1,536），其余六类为对照。只用已验收的 a6_select 做初查，独立报告已验收的 a6_recheck 作为主读数，不合并、不以初查改方案。每个面板 576 件，原 A6 与 A10 的前向均为每件三问一批，每件按面板内序号只用 Global、DIV、Pool 中一路。各方法同件同路由配对，每件等权，另报各路由分母。
2. **主读数**在真值可见且属于其余六类的所有工件上，去掉空项与具体真值后，用两种稀有错误选项分别与其余五个错误选项比类型候选分数。每次胜为 1，平为 0.5，负为 0。先在件内平均十次比较，再按件平均。训练诊断预测两网该值均下降。结果若上升或不稳定，保留反例。该项只测错误选项间的相对偏好，不能代替稀有类别召回。正常和当前视角不可见两组另用两个稀有项对其余六项，件内平均十二次。另列 YW、BX 各自读数。
3. **任务读数**按真值可见的稀有组、其余组及可见总体分别报告正确类型对另七项的胜率（平局计半）、去空严格第一、去空条件 CE、原生类型答对、类型选空、非法、可见性报警、实际三问全对。正常与不可见件分别报可见性误报、类型误报、误选稀有类型、选空及非法。实际答案按全词表首选，非法计错且不计空。每项按真值分组，保留漏报，不按预测筛样本。二值报同件 0→1、1→0。
4. 两阶段均给工件数、产品数及按 24 产品配对重抽的差值 95% 分位区间，沿用种子 20261228、2,000 次。少于 24 件或 6 个产品只列描述读数，不给区间或作稳定性判断，空组留空。候选对、网络、路由与同件三问都不计为独立重复。区间不覆盖训练种子或探索选择。即使名次下降，也不能据此归因于候选梯度的单独作用。

## 复算与准入

[独立读数入口](../lt/gradient_transfer.py)只接受 [gradient_choice](../lt/gradient_choice.py) 已完成的相应阶段。先按该阶段 summary.json 的已验收 SHA-256 核对选择记录、训练分支、全部输出和权重清单，再从 sources.csv 确定六个 384 步 Run。A6 的原 CE 在此步是 original。A10 的 negative 和 matched_negative 沿用相同题面、参考与路由。按题号和布局复核视觉输入、位置、语义顺序与全词表首选，再与原 points.csv 中可对照的各组二值均值交叉核验。每件 64 个待检视觉token、16 个参考视觉token。

**选步面板**　以下命令为 `unverified`，在 E001 目录执行。变量 `selection` 是正式 A10 选步评分目录，`selection_sha` 取其已验收 summary.json 的摘要。不能用 gradient_choices.json 自身的摘要代替。

```bash
source ./env.sh
out="$LT_ROOT/scores/gradient-transfer-select-$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -m lt.gradient_transfer --selection "$selection" --sha256 "$selection_sha" --out "$out"
```

**复查面板**　以下命令为 `unverified`。只有原 A10 复查评分验收后才使用。保留原 `selection`，`recheck` 是 A10 复查评分目录，`recheck_sha` 取该目录已验收 summary.json 的摘要。不要填入历史 A6 复查目录。

```bash
source ./env.sh
out="$LT_ROOT/scores/gradient-transfer-recheck-$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -m lt.gradient_transfer --selection "$selection" --recheck "$recheck" --sha256 "$recheck_sha" --out "$out"
```

读各自的 gradient_transfer_select.csv 或 gradient_transfer_recheck.csv，主行筛 `mode=negative,subset=visible_other,metric=rare_win`。每行 `before` 是同架构原 CE，`after` 是当前模式，`delta` 为后者减前者。`YW_win/BX_win` 是两种稀有错误选项各自相对其余错误选项的胜率。`true_win` 比正确类型与七种具体错误项。`type_strict` 要求正确类型分数严格最高，忽略空项。`type_hit` 要求原生输出命中真值。`type_null` 只计原生选空。`type_rare` 计阴性工件原生误选稀有类型。`up/down` 为 0→1 与 1→0，对报警或选空不预设方向好坏。三路由的工件数相加等于 `n`。面板内少量产品可能在个别重抽中全部缺失，实际有效次数见 `draws`。

## 评分前自查

**local-measurement**　2026-12-28 11:06 UTC · gpu41 CPU 42–43，0 GPU·h。工作树 HEAD `67c791f3f5a24d0a0986d26682d841d947ef2040`，源码未提交。本文最初 2,555 字节为事前方案，SHA-256 `c0ccbd7aa76c148a774af2d27f7858590ccd3a8246ad437fddca671c8083a72e`。已复核训练真值次数和 A10c 表摘要。[七项合成测试](../tests/test_gradient_transfer.py)通过，覆盖换序与平局、非法输出、双向转移、分组为空、小分母、面板准入、视觉布局漂移及原生均值交叉核验。此为同一作者自查，尚未读取任何选步或复查面板。测试日志目录为 `$LT_ROOT/scores/gradient-transfer-test-20261228T110634Z-5e8ff867-e8e9-4b1a-9a64-ca6dcb0e94ac/`。

```bash
source ./env.sh
d="$LT_ROOT/scores/gradient-transfer-test-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$d"
echo "$d"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_gradient_transfer.py -v 2>&1 | tee "$d/tests.log"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 42-43 timeout 1400 "$LT_PY" -B -c 'from lt import gradient_transfer as t; t.training_lock(); print(t.TRAIN_SHA)' 2>&1 | tee "$d/training.log"
sha256sum "$d"/*.log lt/gradient_transfer.py tests/test_gradient_transfer.py records/GRADIENT-TRANSFER.md
```

## 2026-12-28 11:10 UTC 修订 · 仅对正式复查做辅助机制诊断

**本节优先，撤销上文所有选步面板的初查、逐类取分、区间和输出，选步命令作废。** 修订前全文为本文前 6,509 字节，SHA-256 `8790623e687e19014678c0a45f43a58eba240ba624502912cfea5dbd71a48254`，原文及事前方案摘要均保留。修订时 A10d 尚未打开选步或复查面板。原稿误将冻结步数视作可以复用选步工件的理由。[工件使用边界](SELECTION-DATA.md#使用边界)限定 a6_select 只用于比较预先指定的候选步数。按 [A8b 修订](SCHEDULE-ALARM.md#2026-12-28-修订--只在复查上描述排序和报警)同一边界，A10d 不读选步清单、选步预测或选步统计表，选步目录只取 A10 的 gradient_choices.json，核对正式复查引用的收据与权重。

唯一允许的面板为 [gradient_choice](../lt/gradient_choice.py) 正式验收后的 a6_recheck，沿用上文复查命令和 gradient_transfer_recheck.csv。仅此面板沿用原方案的六个固定 384 步端点、每件单路由三问配对、主读数、敏感性分析、分母及重抽规则。该组已见产品和支持的开发工件仅用于描述性拟合诊断，不再选步、择网、定阈值或改主比较。

### 修订验收

**local-measurement**　2026-12-28 11:13 UTC，gpu41 CPU 42–43，0 GPU·h。含优先修订的前 7,785 字节 SHA-256 为 `5950ea622b0bdd18adfd0f9109b31687b89d3ab1fad00891b12851a2ba12b5b6`。程序同时核验事前方案和修订。正式复查命令仍为 `unverified`。传入的 `--sha256` 必须是已验收的 A10 复查 summary.json 摘要。首先核验阶段、面板、训练出处、原评分代码和复查全套输出，按该摘要中引用的选择收据核对权重。逐个确认六个运行的标签、配置、选择收据摘要及唯一面板均吻合，随后才核验对应预测。

修订后按上文自查命令仅运行合成单测，9 项通过。覆盖缺少 `--recheck` 的旧命令、将选步摘要传作复查、收据错配、选步运行及混入选步清单的拒绝路径。合成通过例只允许选步目录中的 gradient_choices.json 参与核验。未读取真实选步或复查数据，未执行正式评分。此为同一作者自查。最终日志为 `$LT_ROOT/scores/gradient-transfer-test-20261228T111333Z-71217a73-e79e-4ced-86d3-60d0f465033a/tests.log`。

| 文件 | SHA-256 |
|---|---|
| tests.log | `e832dc71f0b801f21b4a67b7beb562e4cbffc17e3b6fbc4eb9b628e9b6402085` |
| [分析入口](../lt/gradient_transfer.py) | `a6f4a55b97cb54d629bf2c3102aad066928e03e62f7039ddb6c20b228c98b02e` |
| [合成测试](../tests/test_gradient_transfer.py) | `baec08f44d76a9b27f31e76aecbc5e2a35aff8ec5ba1cac6c738b5581e277698` |
