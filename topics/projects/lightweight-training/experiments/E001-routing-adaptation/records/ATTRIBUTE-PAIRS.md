# J4 单属性变化的真实训练图组

2026-12-28 · Tier 3 · gpu41 CPU 24–27 · [清单生成](../lt/attribute_pairs.py) · [测试](../tests/test_attribute_pairs.py) · [J2 母协议](MATCHED-TRAIN.md)

**local-measurement**。仅生成外部训练草稿，未发布到 manifests，未前向或训练。用已锁 `tune_plus_1536` 的原图引用与语义真值。统计和对照仅涉及训练角色，未解码图像，未读评估题单或预测。

## 可配性与设计

同产品、同机位、同首张正常支持下，先枚举两个可见工件。T 表示同象限异类型，L 表示同类型异象限。有共享端点的候选分别 578、464 对。给每对再配同条件下不同的正常件 N 和不可见件 I。共有 89 个产品机位可用，工件互斥下最多 160 个四件组。以独立的 NetworkX 最大基数匹配复验每个机位的可见边数，再与 N 和 I 数取最小值后合计，得到相同容量。

- 每步两个连续四件组，T 和 L 各一组，两组产品不同。每组前两件为可见，再放一件 N、一件 I。各步恰为 4 可见、2 正常、2 不可见，48 步共 384 个不同工件、1,152 问。组内既可对照 VV 的单一变化，也可用同一题面、同一支持比较可见与两种阴性。一个组内的多个比较会复用工件。
- 对每个产品机位，用子集动态规划枚举互斥 T、L 数量并保留剩余诊断容量。全局取 T、L 各 48 个，每产品每类 1–3 组，合计至多 5 组。依次最小化每产品组数相对 4 的平方差总和和两类组数差的平方和，再最大化可保留的诊断组数、覆盖机位数，最后降低机位集中度。相同目标用固定哈希顺序确定。不使用预测、正确字母或可见面积选样。
- 24 产品均有 T、L。end_cap 与 zipper 各仅容纳 2 组，另 18 产品各 4 组，4 产品各 5 组。覆盖 81 个产品机位，C1–C5 各 19、17、19、19、22 组。192 个可见件含 133 微小件，口径为 0 < mask_pixels × 400 < 1024²。左上、右上、左下、右下各 57、58、36、41。八类 AK/BX/CH/HS/PS/QS/YW/ZW 分别 28/3/21/28/6/48/4/54，稀有类不足以单独估效。
- 同一步八件均用同一套英文三问，沿用 J2 的 48 套按批次循环菜单。各语义在各字母槽按批次出现 vis 24 次、type 5–6 次、loc 9–10 次。按件统计实际正确字母依然不平，vis 为 192/192，type A–I 为 44/43/34/51/36/40/49/46/41，loc A–E 为 89/83/79/62/71。T 先、L 先各 24 步；各类 VV 以图像摘要排序与反序各 24 次，NI 两个顺序也各 24 次。

## 暴露边界

按工件、视图、原文件摘要和 RGB 摘要复查，四种交集计数一致。首支持计不同视图。A2-original 用登记的 3,072 件清单的前 192 × 8 件，与该次 stream 逐项核对视图、支持、序号和题号。tune 为母清单前 384 件。各锁见 summary.json。

|训练历史|与 J4 待检重复|与 J4 首支持重复|与预留待检重复|与预留首支持重复|
|---|---:|---:|---:|---:|
|A2-original 第 192 步|0|81|0|34|
|J2|127|81|0|34|
|tune|127|81|0|32|
|J4|384|81|0|26|

J4 有 47 件同时落入 J2 和 tune，177 件与二者均无重复。扣除以上训练曝光后剩 711 件。保留的 49 个完整四件组是给定约束下的最大剩余容量，T 25、L 24，196 件来自 17 产品、34 个产品机位。仅在外部 `diagnostic_indices.jsonl` 查阅 `source_indices`，按零起点索引原始 `tune_plus_1536`，顺序 VVNI。不向训练提供这批索引。它们仍属于训练区，可能在其他专项训练中出现，且与 J4 共用 26 张支持，不能称全局未见、跨产品迁移或独立外测。未重新筛查近重或重做历史数据角色隔离。

## 接入边界与反证

`lt.attribute_pairs.grouped_quartets(rows)` 严查完整草稿并按源序返回 96 个四元组。每件 `version=lt-j4-v1`，`quartet_id`、`quartet_kind` 指同一 T 或 L 组。连续两件共享 `pair_id`，`pair_side=0,1`，`pair_kind` 为 T、L 或 NI，`pair_batch=0..47`。三问均带父题号，只重排选项并重算正确字母和新题号。组别、槽位、真值、哈希、ID 仅用于审计和监督，不应进入模型提示。训练须保持组内请求相互独立，不能拼接两图或让答案读取组内序号。

**workspace-inference**。即使记住某组，只看题面、产品机位和正常支持，组内给固定答案每问最多正确 2/4。只看两件可见时，固定答案却可能把不变属性全部答对。因此优先比较两个真实可见件在变化项上都正确、同时保持不变项，以及逐件联合真实命中。双差增大仍可能来自尺度变化。J2 的可见对同时改变两项，工件与组构成也不同。检验损失贡献应共享 J4 同一清单、同序、同起点、同更新次数及视觉token 预算，不宜直接相减解释 J2 或 J3。

## 证据与重放

外部目录 `$LT_ROOT/scores/attribute-pairs-f35ff9d2-27ed-4286-9199-b6d6b25b7e65`。六项测试通过，异进程重建的三份文件逐字节一致。复验不改文件。

|文件|SHA-256|
|---|---|
|j4_attribute_384.jsonl|`68c4d7aae3739e836cd4880eca5b788d4e64799f5b84fcacd06cc21da5acc45c`|
|diagnostic_indices.jsonl|`75ce30b7e42f5be975681c187de54347cb3c8c93dfa3d3c82973348a3a167fb9`|
|summary.json|`cd734ed84af3e86313938b47bf6cdafca1e5f3e310fa553bbd00535f4c7c0a78`|
|tests.log|`dceccd4cdf95b5291ccdcd0dac627029f95b3de262d7ddd9f44b99a168ce25de`|

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
D="$LT_ROOT/scores/attribute-pairs-f35ff9d2-27ed-4286-9199-b6d6b25b7e65"
PYTHONHASHSEED=791 timeout 90 taskset -c 24-27 "$LT_PY" -B -m lt.attribute_pairs --root "$LT_ROOT" --verify "$D"
J4_TRAIN_TEST=1 timeout 90 taskset -c 24-27 "$LT_PY" -B -m unittest discover -s tests -p test_attribute_pairs.py -v
```

首次在全新目录生成使用同一模块的 `--out "$D"` 替代 `--verify "$D"`。脚本只接受 scores 下以 `attribute-pairs-` 开头的新草稿目录。

## 发布到训练清单

2026-12-28 · local-measurement。按上文命令以默认环境哈希种子在 12–15 核另起进程核验三份文件一致。独立读取草稿字节和汇总摘要，重验 96 个四件组与全部训练角色，通过排他创建发布 `$LT_ROOT/manifests/j4_attribute_384.jsonl`，发布后复核摘要仍为 `68c4d7aae3739e836cd4880eca5b788d4e64799f5b84fcacd06cc21da5acc45c`。剩余 196 件索引不进训练目录。
