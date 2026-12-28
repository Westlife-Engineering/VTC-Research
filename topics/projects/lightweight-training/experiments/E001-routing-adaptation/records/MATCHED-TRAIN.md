# J2 同题异图训练

2026-12-28，gpu41，Tier 3，限 CPU 8–11。local-measurement。只读已锁训练源 `tune_plus_1536.jsonl`，哈希 `237ee73f324d345222e72e541992e0499e4cc98e6ad5c7c4d21d40b04875c281`。工件隔离及历史像素审查沿用 [TUNE-EXTENSION](TUNE-EXTENSION.md)。本次重核角色、身份、题目、文件和像素摘要，未重新解码图片，未打开开发、校准、封存或预测。未发布共享清单或训练模型。

[生成脚本](../lt/matched_train.py) 只接收锁定源。草稿 `j2_matched_384.jsonl` 的 SHA256 为 `bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8`。全部证据取 `$LT_ROOT/scores/matched-train-15f5e6a3-383f-454a-a920-c016ff5bd4d4/draft/`。上一级为初版分层单独排菜单的试构建，因菜单可能透露层别已弃用。

## 取样与题面

在同产品、机位、同首张正常参考内枚举无序边。VV 必须两图都可见，类型与位置均异。NI 为正常配不可见，VN 为可见配正常，VI 为可见配不可见。按 NI 候选量从少到多遍历产品，每产品按 NI、VI、VV、VN 各取两对，始终移除已用件。优先产品内与全局少用机位，再以固定域和 seed 42 的 SHA256 对图像摘要排序。该规则在锁定源直接取满，未按模型得分或正确字母调参。

|层|可选边数，允许共享端点|选中对数|可见数|微小数|vis 字母次数|type 字母次数范围|loc 字母次数范围|
|---|---:|---:|---:|---:|---:|---:|---:|
|VV|1153|48|96|69|48/48|8–16|13–24|
|NI|1174|48|0|0|48/48|10–12|18–20|
|VN|2462|48|48|35|48/48|9–12|14–23|
|VI|2408|48|48|35|48/48|6–16|17–22|

- 384 个不同工件、1,152 问，192 可见、96 正常、96 不可见，含母清单前 384 件中的 120 件。微小按 0 < mask_pixels × 400 < 1024²。24 产品各 16 件，120 个产品机位组合全部覆盖，C1 至 C5 各 39/38/38/39/38 对。两侧参考视图、工件、原文件摘要与 URI 一致。首图参考摘要与查询摘要零交集。
- 每批四对连续，四产品互异，各层一对。两轮各 24 批，每轮固定哈希重排产品，对四层取不同循环偏移，批内重排层序。各层恰有 24 对翻转左右。VV 翻转前按图像 SHA 排序，其余按层名顺序。四个可见件不同类型数为 2/3/4 的批数为 4/29/15，象限为 13/30/5。
- 每批八件共享三问全部题干和选项。vis/type/loc 保留 2/9/5 项完整英文与题干。按字段独立哈希打乱语义表再循环分配各槽，按 48 批打散，生成过程只依赖字段、固定种子与批次，不依赖真值。48 套三问组合各用一批。各层按对统计，每个语义在每个槽位出现 vis 24 次、type 5–6 次、loc 9–10 次。正确字母频率仍受真实标签影响，全体类型 A–I 为 41/43/45/45/44/36/34/49/47，位置 A–E 为 74/80/72/87/71。
- 可见类型 AK/BX/CH/HS/PS/QS/YW/ZW 为 31/2/14/42/7/45/1/50。左上、右上、左下、右下为 45/58/49/40。稀有类别不足以做分类型强结论。

## 接入与解释

`lt.data.load_rows(path)` 返回 384 件，`lt.matched_train.grouped_pairs(rows)` 严查完整顺序后返回 192 个二元组列表。顶层 `version=lt-j2-v1`，附 `pair_id`、`pair_kind`、`pair_side`（0/1）、`pair_batch`（0–47）。每题保留 `parent_question_id`，另按配对、字段、父题和完整提示生成新 ID。仅三问，移除 binding。训练配置不带 `pair_mode` 这个键，以免进入多视角训练。设 `fields=["vis","type","loc"]`、`slots=[0]`、`start=0,stop=null,stride=1`，同批使用同一路由和预算。只将参考、查询图和 prompt 交给模型。侧别、层别、身份、摘要和标签均不进入提示。

workspace-inference。共享菜单使每套题面均有 4 可见、4 阴性。菜单与产品合用仍能定位到一对，120 个产品机位组合中有 14 个全可见、9 个全阴性。若不看查询图而在同一对始终给相同答案，即便记住每对的答案集合，vis 最多 288/384，type 与 loc 各最多 240/384。故报告异真值子集上两图同时正确和语义差值方向，vis 用 VN/VI 的 96 对，属性用 VV/VN/VI 的 144 对。NI 三题同为阴性，不施加异真值排序。VV 两侧 vis 均为 Yes。CE、成对排序和反证应共享这同一清单、更新序、图像开销和初始化，避免与原 tune 384 直接相减解释成损失贡献。

## 复验

[单测](../tests/test_matched_train.py) 4 项通过。以 CPU 替换 Host、设种子、磁盘检查和训练函数，实际走 worker.main 到常规训练分发，重放 learn.stream 的 384 件、首图参考和 1,152 个题号。未验证真实设备前向。`draft/summary.json` 与独立进程 `draft/replay.json` 字节一致，哈希 `7c44a43fb2b2bae4917979cdf76032f0e6231053cb64d580d8a97c031549436d`。另见 `tests.log`、`diagnostic.py` 和 `diagnostic.log`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$LT_ROOT/scores/matched-train-15f5e6a3-383f-454a-a920-c016ff5bd4d4"
src="$LT_ROOT/manifests/tune_plus_1536.jsonl"
draft="$TMPDIR/draft/j2_matched_384.jsonl"
timeout 60 taskset -c 8-11 "$LT_PY" -B -m lt.matched_train --source "$src" --verify "$draft"
timeout 90 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_matched_train.py -v
timeout 60 taskset -c 8-11 "$LT_PY" -B "$TMPDIR/draft/diagnostic.py"
```

首次生成草稿使用上面的 `--out "$draft"` 代替 `--verify "$draft"`，只允许新建。正式导出已于 2026-12-28 在 gpu41 上完成。先对草稿运行上述核验，再以相同源运行 `"$LT_PY" -B -m lt.matched_train --source "$src" --out "$LT_ROOT/manifests/j2_matched_384.jsonl"`。正式清单与草稿逐字节一致，另用 `--verify` 复查正式路径。输出 `$LT_ROOT/logs/j2-release.log` 的 SHA-256 为 `7c44a43fb2b2bae4917979cdf76032f0e6231053cb64d580d8a97c031549436d`。

## 训练比较

[四个目标](../lt/matched_objectives.py) · [单测](../tests/test_matched_objectives.py) · [八份配置](../configs/j2.json)。复制 A2 原序 192 步共享权重后冻结，分别训练 map 与 B6 原位内容。每件用 64 个待检、16 个正常参考视觉token。每对图三问独立编码，六个请求成批并行。训练中两图的特征从不出现在对方的请求。每批平均八个工件的三问交叉熵。同一对内，只有真值不同的字段加入配对损失，每批共 8 个。VV 只含类型和方位，VN 与 VI 各有三问，NI 不贡献额外损失。每种额外损失以八个变动字段的均值为单位，在前三批对上投影梯度定标，比例 0.30，权重上限 1。

令 x、y 分别为本图真值相对另一图真值的候选分数差，两侧正号都代表偏向自己的真值。写 S(u) = log(1 + exp(u))。

|目标|额外损失|希望辨别的效应|
|---|---|---|
|task|0|完全相同的题目、样本与先后顺序|
|point|[S(−x) + S(−y)] / 2|强化相同竞争项，仍逐图惩罚|
|difference|S(−(x+y)/2)|只看换图后的相对移动，可抵消两次请求共同的候选偏好|
|weak|S(log((exp(−x)+exp(−y))/2))|强调偏好较弱的那张图，减轻单边过度自信掩盖另一张图答错|

在 x = y 时，后三者相等。difference 可在只有一图正确时分数很高。区分相对偏好、两图各压过对方真值、两图各自首选正确。新题单只与原 384 件 tune 重合 120 件，与 J1 不能直接作损失归因。执行前通过四项题单测试和四项目标准确性、批次、反传与记录检查。正式 GPU 训练和质量待测。

## 原图部署与复核

2026-12-28 · local-measurement。八臂短调与[双序部署](../configs/j2-dev.json)均登记通过。原题面 [B1 结果](../results/matched_train.csv)与[并列](../results/matched_train_ties.csv)，两序均答对按 S1-J2order、S2-J2order 计。每组各 96 个可见件。以下为原序及倒序同时答对三问的工件数。

|写入|task|point|difference|weak|
|---|---|---|---|---|
|map|14 + 13|15 + 14|15 + 14|15 + 15|
|peak|17 + 13|17 + 17|17 + 17|17 + 15|

[同题异图复验](MATCHED-TRAIN-AUDIT.md)和[选摘](../results/matched_train_control.csv)。difference 相对 point 的双差均值在八种主比较都增加，实际四答全对并不一致。map 异象限对的偏好方向提高 3.38 个百分点，区间约 [+0.66,+6.96]，两图两序全对只多一对。peak 两个主要附加损失对双序三问的净增全来自第二组。可见件之间类型 83 对无一逐字同题，定位 74 对仅 3 对逐字同题。不能把共同语义下的平均偏好当作消除了题面影响。下一步检验双差增加是否伴随整体分数放大。
