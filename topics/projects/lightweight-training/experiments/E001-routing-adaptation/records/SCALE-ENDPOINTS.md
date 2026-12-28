# DScale12 · 每个训练端点的监督量、成本与三组读数

2026-12-28 · gpu41 · Tier 3 · CPU。沿用[训练账本](SCALE-COST.md)与各组主协议。[汇总程序](../lt/scale_endpoints.py)按 `study, arch, mode, step` 保留每条分支的所有候选。用于核对训练覆盖与原始读数，不重选、补测、定阈值或跨研究加总成本。

- **端点与复用**　`mode` 是账本分支，`metric_mode` 是实测来源。DScale5 的 672 步复用 DScale3 的 new，其余组的 384 步共用各自的 original。DScale8 沿用 A7 选定的学习率。同一 `checkpoint_sha256` 在不同路径上重复展示，不增加样本量。DScale4、7 引用的 DScale3 对照按原协议核验，只导出本组账本行。
- **读数**　`train_` 为固定 192 件训练旧题，`select_`、`recheck_` 分别为各 576 件的选步、复查组。每组可见、正常、异常件当前视角不可见占比为 2∶1∶1。`ce` 是可见性、类型、方位三题候选 CE 的均值，各题为 `vis_ce, type_ce, loc_ce`。`hit` 是全部 3n 问首符号命中率。`visible_singles` 与 `visible_vis_alarm` 分别是可见三问全对数、可见召回数，均以 visible 为分母。两类误报数 `normal_vis_alarm, invisible_vis_alarm` 各以同名组为分母。详见[计分](../lt/fit_read.py)与[汇总](../lt/fit_choice.py)。
- **复查缺测**　`selected=1` 沿用原选择。`recheck_status` 中 parent 为共用起点，fixed 为固定步，chosen 为仅因入选而复查的步。固定步在 DScale3、4、7 为 576 和 672，在 DScale5 为 1056 和 1152，在 DScale8 为 576，在 DScale9 为 672。`not_scheduled` 的复查列全部留空。若已获准的端点缺行、重复、出现额外端点或跨表凭据不符，程序拒绝生成。
- **训练量**　`events, questions` 按次累计，工件、图、正常参考、问题与压缩输入各自去重。每题送入语言模型的待检和参考视觉token 分别为 64 和 16 个。`nonzero_lr` 为非零学习率步数。`full_step_s` 含继承段，`suffix_step_s` 只含追加更新。整条后缀作业的 `suffix_gpu_s` 只记在末点，空格表示没有独立计费。不能用更新时间替代部署时延。

## 校验与复算

两份 summary.json 以外部 SHA-256 锁定，逐项核对清单摘要、选择凭据、复查列表、运行来源与训练快照摘要。调用[原审计](../lt/scale_account.py)从登记证据和训练更新记录复算账本并对账每个字段。指标只读已验收的 training.csv 和 metrics.csv，不加载模型、权重、数据或逐题预测。[七项合成测试](../tests/test_scale_endpoints.py)涵盖六组协议及冲突和缺测。

在 E001 目录执行。每个研究重复一组 `--study` 参数即可输出同一张表，路径须为新文件。每组依次打印编号、账本行数、唯一检查点数、未安排复查的行数与账本 SHA-256。

```bash
source ./env.sh
s="$LT_ROOT/scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c"
r="$LT_ROOT/scores/dscale3-recheck-20261228T091032Z-gpu41-465fa3ee-94bc-4657-b9e9-f9096671827c"
a=a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830
b=4e520a6c587c30550dabdf8b20671ca4c5ec390a3d02f1ac08c03faf6ff0d046
out="$LT_ROOT/tmp/dscale12-$(cat /proc/sys/kernel/random/uuid).csv"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 38-39 timeout 600 "$LT_PY" -B -m unittest discover -s tests -p 'test_scale_endpoints.py' -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 38-39 timeout 600 "$LT_PY" -B -m lt.scale_endpoints --study 3 "$s" "$a" "$r" "$b" results/scale3_ledger.csv --out "$out"
```

**local-measurement**　[DScale3](SCALE-RESULTS.md) 单组校验得到 24 行、20 个唯一检查点。6 行 480 步未安排复查。[账本](../results/scale3_ledger.csv) SHA-256 为 `e4eba8cf4ecc31b9ed89da0553062115f6dbae7b5a3bffdc81b947e323d1f7ab`，单组导出为 `33533a5a39a91b62cc858e79791e51db392bbd8facb30c3573235ebc36dc0016`。三次导出逐字节一致。

## 六组正式端点联合验收

2026-12-28 13:09 UTC · local-measurement。[完整表](../results/scale_endpoints.csv) SHA-256 `c680194ca0df1bc6b2824513759309a931b5c57a6ca416b7f5205397e7f9d0c0`，已另建文件重跑并逐字节核对。[固定步图](../results/scale_endpoints.svg)与[读图说明](ENDPOINT-PLOT.md)按各自父模型作差。下表中的候选含共享起点，物理检查点按 checkpoint_sha256 去重，选中父项指选步规则没有采用任何新增步。

|研究|路径|候选位置|本组不同权重|本组复查权重|选中父项|选中最后一步|后缀训练 GPU·h|
|---|---:|---:|---:|---:|---:|---:|---:|
|DScale3|6|24|20|14|3|3|1.28367|
|DScale4|8|32|26|18|3|5|1.70940|
|DScale5|6|36|32|18|0|2|2.10920|
|DScale7|8|32|26|18|3|4|1.71343|
|DScale8|8|32|28|15|5|3|1.70908|
|DScale9|4|16|14|10|0|0|.85423|
|跨组去重|40|172|138|85|14|17|9.37901|

- 共 172 个位置，其中 40 个父项、68 个固定步与 11 个仅因入选而复查的位置，另 53 个未计划复查，保持空白。138 个不同权重有训练及选步读数，85 个有主协议复查。这里未把 [DScale5c 增补共同 960 步的两次重放复查及 DScale5e 六次权重平均](LARGE-RESULTS.md)混进主协议。后缀 GPU 时间只统计各分叉本身，不含其父级训练、缓存、推理、选步与复查。
- 每条路径将首个固定复查步与自己的起点相比，固定训练旧题的 CE 在 29 条下降，其中 18 条的复查 CE 上升。11 条复查 CE 下降的路径中有 8 条可见召回下降。17 条选择末点，另 14 条退回父项，其余 9 条选择中间时点。各组时段、训练难度和父权重有差异。不能把 18 条都标记为过拟合，也不能把 40 条当作独立重复。
- 对照表展示某条路径相对自身起点的变化。要判断同样一段算力花在哪里更有用，优先看[同网络同一步相对重放](EXPANSION-CONTRAST.md)和[学习率交互](RATE-SCALE-RESULTS.md)。

```bash
source ./env.sh
out="$LT_ROOT/tmp/dscale12-$(cat /proc/sys/kernel/random/uuid).csv"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 taskset -c 38-39 timeout 600 "$LT_PY" -B -m lt.scale_endpoints \
  --study 3 "$LT_ROOT/scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c" a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830 "$LT_ROOT/scores/dscale3-recheck-20261228T091032Z-gpu41-465fa3ee-94bc-4657-b9e9-f9096671827c" 4e520a6c587c30550dabdf8b20671ca4c5ec390a3d02f1ac08c03faf6ff0d046 results/scale3_ledger.csv \
  --study 4 "$LT_ROOT/scores/dscale4-select-20261228T093544Z-gpu41-7ec9056e-eb04-477d-a695-4a02186c9581" 61b81143b175d37d8cf8a03104fbc030bbf44126beb554251b9d195259d2b605 "$LT_ROOT/scores/dscale4-recheck-20261228T125830Z-gpu41-cf842ae2-31bf-4360-b1da-82b28f2f2fb2" 848c336db5d888060a9dc81b393c6bdf91ae7e0b2a42599c29114b16e5590e81 results/scale4_ledger.csv \
  --study 5 "$LT_ROOT/scores/dscale5-select-20261228T104352Z-gpu41-914041a4-a68f-4a46-9d1d-f48107df2f8e" f76b6b89df7a2fc49040f759c937bf3603c8ce4c6644c7b897a446132c3993df "$LT_ROOT/scores/dscale5-recheck-20261228T125416Z-gpu41-770b02b9-f096-4659-8a2e-67c137a13cd5" b588d774144e76e240eec7006ffc09d1ac3e52485d429b69e94ca98e74dd126a results/scale5_ledger.csv \
  --study 7 "$LT_ROOT/scores/dscale7-select-20261228T123217Z-gpu41-fadab3c7-e616-4ddc-8280-ec68b72db0a5" d4c02dccd1e79d01e39390279411091210a2f0a5757cdf590acfb12c034b748f "$LT_ROOT/scores/dscale7-recheck-20261228T130418Z-gpu41-42eee420-54bc-4774-8be6-7a2d2fe020a1" f999b65a0b754efcff6460a9f51b235f4a09fe14f58262262900fcfa6983e181 results/scale7_ledger.csv \
  --study 8 "$LT_ROOT/scores/dscale8-select-20261228T120748Z-gpu41-3a4944ec-d8f2-48ee-b27b-4739644509b5" 36824765e57399b2733e94af8cc49b232fb639d2f21dad6feef24626b4d653ea "$LT_ROOT/scores/dscale8-recheck-20261228T130824Z-gpu41-9c894c06-649e-4063-8804-f47530e218ae" 564c4d896bf9637a6e5b708f674bf959194c12738a3e37bcb2cac5c25ed122c0 results/scale8_ledger.csv \
  --study 9 "$LT_ROOT/scores/dscale9-select-20261228T120024Z-gpu41-5cddc29b-26bf-411b-b898-701770e8dc98" 9892b4cb5d9f2ee1084a18bd1f4a3e09e25501c495651a65b38cf6a39bacbad9 "$LT_ROOT/scores/dscale9-recheck-20261228T130033Z-gpu41-4de84ae8-e7c1-436c-b7cd-837ef1c4d70b" 17db6507deaa06d3d3f1259f503fac6865bb6cd91f2076700e01259c4a422360 results/scale9_ledger.csv \
  --out "$out"
cmp results/scale_endpoints.csv "$out"
```

## DScale12c · 按独立 CE 选步，实际问答也会更好吗

2026-12-28 13:32 UTC · gpu41 · 仅 CPU · local-measurement。这是看过 DScale12 后的描述性复算。用已锁定的 selected=1 对照**同一路径的首个固定复查步**。DScale3、4、7、8 为 576 步，DScale5 为 1,056 步，DScale9 为 672 步。固定步来自各组主协议，没有按复查表现挑选对照。区别于上节的固定步减父项。每个网络每条路径只计一次。全部 40 对检查点的有序摘要对不同，仍可共享单端权重。

**平均 CE 的改善可以迁移到复查，三问收益经常没有随之出现。** 40 条里只有 DScale7 的 MLP-512 双轴选中原固定步。其余 39 条中，37 条选中权重的复查 CE 较低，其中 27 条的可见三问全对更少，26 条还同时减少了正常误报。另两条复查 CE 较高的均为 DScale9 的 MLP-512，也都减少了可见三问全对。每条均计 576 件复查、288 件可见、144 件正常、144 件不可见。

![独立选步相对预定固定步，逐路径对照](../results/scale_selection_gap.svg)

图中每列为同一条训练路径，按复查 CE 差值排序。青绿色表示改善，橙色表示退步，灰色为不变。误报减少记为改善。颜色仅表示方向，鼠标悬停可查网络、分支、两步位置和净变化。图的 SHA-256 为 `3ffefeb7c7f0e9f848c935155207e9e3b56bdf374ae2dcb88c5b552b5822f84d`。

|所选步与固定步的关系|路径|复查 CE 下降|可见三问减少|召回减少|正常误报减少|不可见误报减少|
|---|---:|---:|---:|---:|---:|---:|
|更早|22|20|17|11|20|5|
|相同|1|0|0|0|0|0|
|更晚|17|17|12|13|16|6|
|换了检查点|39|37|29|24|36|11|

- 差值为所选减固定。在换点的 39 条上，各列差值的中位数分别为 −.0489、−8 件、−13 件、−20 件和 +4 件。正常误报 36 降、1 平、2 升，不可见误报 11 降、3 平、25 升。每列各自取中位数，不能把这些变化拼成一个模型。
- **反例。** DScale5 六条长轨迹的复查 CE 均降，全部多检出可见缺陷，四条可见三问增加。DScale4 八条同图增广的复查 CE 均降，却全部少答对可见三问。路径共享工件与训练前缀，比较步数和可选范围也不同，不能按独立重复做符号检验，更不能把现象归因于训练长短本身。
- **workspace-inference**　CE 仍适合衡量概率预测，但同时混入两类负例的置信度。值得在将来预先固定双误报约束和可见任务目标，给两种选步规则相同候选数和工件，最终只在未参与选择的工件复核。这里未用复查工件试选新规则。各路径完整搜索的成本均已发生，不能从选到较早步数反推节省的 GPU 时间。

[逐路径表](../results/scale_selection_gap.csv) SHA-256 `552bae6a8bfc882d0f93fb971a560fe729cb52e9e6a3a5ba951ae4f64a41c8a6`，含两个权重摘要、实际非零学习率步数差、题次与工件差、分字段 CE 差。来源为本页锁定的 scale_endpoints.csv。[程序](../lt/scale_selection_gap.py) SHA-256 `b8c706ed216211d98c2bf2098159c0863692f850ddf44063f53beb4ffe4fdf31`。[三项合成测试与一项实际数据作图检查](../tests/test_scale_selection_gap.py)通过。另将原表在内存中按路径关联，直接取 fixed 中最小步与 selected=1，复核 40 对权重、步数和所有差值，最大绝对偏差小于 10⁻¹¹。这次交叉核算为同一作者自查，早先[独立复核](SCALE-RELEASE-REVIEW.md)的范围仅至源表。

```bash
source ./env.sh
out="$LT_ROOT/tmp/scale-selection-$(cat /proc/sys/kernel/random/uuid).csv"
taskset -c 28-29 timeout 40 "$LT_PY" -B -m lt.scale_selection_gap --out "$out" --plot "$out.svg"
cmp "$out" results/scale_selection_gap.csv
cmp "$out.svg" results/scale_selection_gap.svg
```
