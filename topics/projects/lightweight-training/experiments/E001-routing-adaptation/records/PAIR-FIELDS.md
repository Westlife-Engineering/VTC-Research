# P3 同件视角的三道单问

[派生模块](../lt/pair_fields.py) · [CPU 测试](../tests/test_pair_fields.py) · [P1/P2 原协议](MULTIVIEW.md) · [视角监督](../TRAINING.md)

**建议**　先比较 strict 的三单问 Task、同件 Change 和批内异件 Change。三臂共用 74 个原始完整批、同一初值、同一固定路由与视觉token 预算。若要与 P2 的可见性单问比较，在相同 74 批另跑仅 vis，不能直接把原 96 步与 74 步之差归给监督。需要保留全部 384 件变化、384 件双正常时，使用 masked。两种策略都从原始 pair_train 内存派生，未修改清单、未新增工件、未接触开发或校准数据。

## 训练清单验收

gpu41 CPU，Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`，以下为 local-measurement。每批八件同产品同机位组合，含左可见右不可见两件、左不可见右可见两件、双正常四件。每件两个视角独立读图。训练支持与查询工件分离。

| 计数 | strict | masked |
| --- | ---: | ---: |
| 完整批 | 74 | 96 |
| 变化件 / 双正常件 | 296 / 296 | 384 / 384 |
| 可见 / 不可见 / 正常视角 | 296 / 296 / 592 | 384 / 384 / 768 |
| 微小可见视角 | 229 | 287 |
| vis / type / loc 单问 | 1184 / 1184 / 1184 | 1536 / 1536 / 1512 |
| 可比较的 Change 对数，vis / type / loc | 296 / 296 / 296 | 384 / 384 / 336 |
| 双正常可用对数，每字段 | 296 | 384 |
| 产品数 / 不同首张支持照片数 | 23 / 85 | 23 / 95 |

- 384 个可见视角均有唯一类型，原文件 mask SHA-256 和四象限像素逐张复验通过。384 个均有唯一面积最大象限，但仅 360 个达到 [原门槛](../lt/data_build.py) 60%。其余 24 个已在原清单标为 `loc=None`，其中 20 批各缺一个、2 批各缺两个。strict 删除这 22 个完整批，包括 64 个另有合法定位的可见视角。masked 保留所有请求，只省略 24 道无法监督的定位题，不填无缺陷。
- 1,152 个阴性视角无对应 PNG。384 个不可见视角的 `positive_sibling` 都指向同件另一张有非空掩码的图片，218 个正好是配对中的可见图。其他视角仍独立验配对可见图的掩码。不可见只回答当前图无可见缺陷，不能进入 Stable。类型用清单码和同件 NG 路径核对，没有引入其他视角或工件的类型真值。
- 类型菜单含八类和无缺陷。masked 可见件 AK/BX/CH/HS/PS/QS/YW/ZW 分别 54/2/24/85/13/81/0/125，strict 为 42/2/19/62/10/61/0/100。YW 无正例，BX 仅两例。strict 的左上、右上、左下、右下分别 33/53/107/103。微小定义为可见且掩码面积乘 400 小于 1024²。
- 原 vis 的题 ID、文字、选项和答案原样保留。type 和 loc 沿用训练模板，每种菜单在原批序上按固定哈希顺序循环移位，每批 16 张图共享各字段题面，排序不读取真值。两版重合样本完全同题。由于剔除整批，strict 的 vis 正解 A/B 为 624/560，type 每字母 111–146，loc 为 206–262。masked 相应为 768/768、158–184、299–307。不能据此假设不存在文字或机位先验。

## 错配对照及接入

1. 先整份载入 `pair_train.jsonl` 并核锁，再切分完整八件批。原 `grouped_pairs` 和 `validate_pairs` 要求仅有 vis。派生前调用原校验，派生后不要再送回旧入口。外层 `field="vis"` 描述原可见性关系，各视角实际题目以 `questions` 字典为准。下面是待接训练器的接口示例（unverified）。
2. `examples` 对变化件使用原 `permuted_group_id` 两两交换右视角。同产品、左右机位、可见性方向、正常支持及题面不变，双正常保持同件。单问 CE 永远使用图像自身答案。每批交换前后逐图、逐题曝光一致，不能把左件缺陷类型写到来自另一件的右图。错配时可见侧可能变，具体缺陷监督从实际可见图取。若辅助项是线性且两侧可加分离，两两换图后批总梯度可能不变，须核对实际损失和梯度。
3. masked 如果只按实际两图是否都有 loc 来算辅助项，虽有 360 对，错配后参与项的阴性视角会改变。按原互换单元共同屏蔽 24 × 2 件，保留 336 对。两种配对逐批、逐字段核实实际问题 ID 多重集完全相同。各字段辅助项按本批各自有效件数归一，分母为零时跳过该项。单问 CE 仍可使用全部合法问题，明确每道有效题的权重，避免缺字段时无意加大另外两题的权重。

```python
from .data import load_rows
from .pair_fields import pair_fields, identity, examples, pair_aux_fields

pairs = pair_fields(load_rows(manifest), mode="strict")
receipt = identity(pairs)
for start in range(0, len(pairs), 8):
    batch = pairs[start:start+8]
    aux = pair_aux_fields(batch)
    for left, right in examples(batch, permuted=permuted):
        fields = aux[left["group_id"]]
        # Compute single-question CE from each view's own questions.
        # Use fields only for the paired objective.
```

## 重放

原始 SHA-256 为 `eb83eda4d0e3ab8315c72212f82f7b744234e6d45cbc590f37e90c8c17a1a150`。规范 JSONL 内存摘要按原键顺序、紧凑 JSON 和换行计算。strict 为 `94556914c96cab477d477281c7b5388c7ae7255c60591bf34d0ea051dfcab95c`，masked 为 `77d367db7c37e3c54e04c680405480ec56a64640903c54f755b7a7d98bc03015`。源码 `lt/pair_fields.py` 摘要为 `e8aa457c755d2e341e16482bcee646659145aba8523d81cfc6728ff250a19c34`。本次基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。

在 E001 目录使用既有环境，限制 CPU 8–11。仅将重放输出写入自己的临时目录。原始自查在 `$LT_ROOT/tmp/p3-pair-fields-20261227T230805Z/`。初查为 preflight.log、strict.log、maskprobe.log、maskstats.log、deltas.log。initial.json 只核单问曝光，final.json 与 replay.json 加入共同辅助曝光校验，逐字节一致，SHA-256 为 `718a52f196ed6db97e38a80dc1830166c5e5e796127d8135ae7d0e4da8c12972`。tests.log 四项测试通过。只做数据与 CPU 验收，未训练模型。

```bash
source env.sh
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/p3-check-XXXXXXXX")"
timeout 300 taskset -c 8-11 "$LT_PY" -B -m lt.pair_fields > "$TMPDIR/final.json"
timeout 300 taskset -c 8-11 env PYTHONHASHSEED=91 "$LT_PY" -B -m lt.pair_fields > "$TMPDIR/replay.json"
cmp "$TMPDIR/final.json" "$TMPDIR/replay.json"
timeout 300 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_pair_fields.py -v
```
