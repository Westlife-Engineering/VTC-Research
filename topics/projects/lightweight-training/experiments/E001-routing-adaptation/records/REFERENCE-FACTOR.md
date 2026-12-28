# X4 · 上下翻转参考图的三条输入路径

[配置](../configs/x4.json) · [输入](../lt/reference_factor.py) · [审核](../lt/reference_factor_audit.py) · [输入测试](../tests/test_reference_factor.py) · [审核测试](../tests/test_reference_factor_audit.py) · [X2](PIXEL-MIRROR.md)

## 固定输入与可反证解释

**workspace-inference**　只翻转参考时，语言模型读到的参考内容、待检图的保留位置、写入各待检视觉token 的偏离信息可能一起变化。用同一张正常参考的原版与真实上下翻转版，分别替换三条输入路径，观察 X2 的端点差异。真实位置、选项、答案及待检图均保持原样。

从左到右的三个二进制位分别控制下列输入。0 为原图，1 为 X2 的 `ref_v`，即缩放到 448² 后在进入视觉塔前上下翻转 RGB。固定 E1-map、单张同机位支持、层 16、wide K64、四题同批、dev1 与 dev2。共 8 臂，`000` 对应 X2 identity，`111` 对应 X2 ref_v。

| 位 | 作用 | 保持不变的核查条件 |
|---|---|---|
| language | `Routes.refs` 决定正常参考 4×4 均值分组，形成 16 个参考视觉token | 同一物理支持、同一位的参考来源、锚点和向量摘要相同 |
| selection | 通过单独的 `Routes.route("wide",64)` 选出原待检视觉token | 同一待检图、同一位的索引、原向量和各题 M-RoPE 相同 |
| map | `.wide` 为第三位的完整 256 格偏离场，取第二位选中位置的分数 | 同一待检图、相同后两位的分数、辅助向量和适配后向量摘要相同；只改选点时交叠位置分数相同 |

`lt.evidence.add_evidence` 会优先读取 `meta.selected_wide`。因此选点阶段不得预填此字段，由 map 阶段写入。八个通道的原分数、相对值、截断、前两峰均值、中位数和尺度均使用第三位。中位数取完整场第 128 个顺序统计量，尺度为 `1.4826 × max(MAD, 0.0001)`。只改选点时会连带改变采样的内容和坐标，以及同一场在新位置的取值。若固定选点后改 map 仍有变化，可支持偏离信息的条件作用。若固定后两位只改语言参考仍有变化，可支持参考内容进入语言模型后的作用。

## 接线与费用

`worker` 在创建原始 host 后调用 `validate(c)`，再执行 `host = ReferenceFactorHost(host, c["reference_factor"])`。沿用 `[host.trace(r) for r in rows]` 保存 `preprocess.json`，记录原待检、原参考、翻转参考与三位对应的缓存键。`lt.learn.inputs`、`Host.pack` 与原题评分无需改动。只接受评估及已有缓存，训练、缺缓存、错误支持槽直接拒绝。

每件统一读取三份缓存，每臂 384 件对应 1,152 次命中、零写入。后两位相同时共享同一偏离场，不同时计算两次全场匹配。语言模型实际收到 16+64=80 个视觉token。X2 的翻转预计算、附加缓存访问及第二次匹配都要另计，未实测端到端速度。

## 独立评分

`lt.reference_factor_audit` 核对八份登记和 [X2](../lt/pixel_audit.py) 两份固定父运行。逐题验证位置与输入长度、首符号和选项、同工件覆盖、权重与提示一致性。要求两个端点的布局、原始及适配后摘要、各 1,536 题首符号编号及候选分数与 X2 完全一致。CPU 按真实缓存独立重算池化、原向量和两套偏离场。选点的保留最小分减舍弃最大分须至少 −10⁻⁵，map 分数绝对误差至多 5×10⁻⁶。旧记录只存选中的分数及额外向量摘要，无法单靠摘要逐位恢复 GPU 上的全场尺度。通过复核算子、独立 CPU 重算和相同后两位的摘要一致性约束该路径。

- `arms.csv` 分臂求均值。实际 `loc`、`vis`、`type`、`binding` 按全词表生成首符号，`singles` 为前三题同件全对。可见件的 `forced_loc` 始终在具体象限中选择，并列按原选项顺序取首项，另报并列率。`loc_gap` 为最高具体位置分减无缺陷分，`loc_margin` 为真值分减最强其他选项分，`forced_margin` 仅在可见件上去空后重算。正常和不可见件分别报告 `alarm`（回答可见）及各属性的具体回答率，非法答案另计。
- `edges.csv` 报四种其他因素组合下的每条 0→1 边及 000→111 变化，`up/down` 给出提高和下降件数，二元正确性时对应纠正和损失。`effects.csv` 的 `main` 是四条同因素边的均值，`interaction` 为二阶差分再平均另一位、或三阶差分，`total` 为 111 减 000。三项主效应通常不直接加总为总变化。
- `shapley` 对三因素六种开启顺序分别计算每步的增量，对同一因素取平均。三项相加为 111 减 000。它是对联合作用的一种分摊，不能据此判定唯一原因。每项先配对工件，再在每组及合并样本内整块有放回重抽产品 2,000 次，保留原工件权重，报告 95% 百分位区间。多项对照作探索性解读。
- `replay.csv` 是端点复核，`cache.csv` 是缓存哈希，`checks.csv` 记录每件两组保留位置重合数及四种选点、map 组合的独立误差。完整输出摘要见 `summary.json`。正式命令在本记录核验时为 **unverified**，`X4_RUNS` 为八个已登记的运行目录数组，D 是新建的 `$LT_ROOT/scores/reference-factor-audit-…`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
LT_X4_REPLAY=1 timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p 'test_reference_factor*.py' -v
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.reference_factor_audit \
  --runs "${X4_RUNS[@]}" --out "$D" --bootstrap 2000 --seed 20261228
```

## CPU 实测边界与版本

**local-measurement**　2026-12-28，gpu41，CPU 20–23，禁用 CUDA。上列测试命令 9 项通过。两端各 384 件，与使用同一缓存的普通 X2 CPU 路径逐件比较，参考与待检槽的 `slot_info` 全等，八维 map 与按完整场独立计算的值全等。对照 X2 GPU 旧布局，两端各 384/384 件的 64 个索引、原始 BF16 向量及参考池化摘要全部一致。未运行 X4 GPU 预测，尚不能确认新旧预测一致或解释定位变化。以下摘要来自测试直接输出，未额外生成新缓存或预测。

| X4 | X2 原始运行目录名 | 最大偏离分数绝对差 | CPU 顺序槽摘要 SHA-256 |
|---|---|---|---|
| 000 | `20261228T010817Z-gpu41-be3dcc36c98946e3aba8596230d5b717` | 5.9605×10⁻⁷ | `3d674dcfbc69ef446cd6ffe0486a0dd407fd7eb4e71382c6290e8c2ce1fd1b6c` |
| 111 | `20261228T010818Z-gpu41-adec7da4a6d341aab7474b7098288882` | 7.1526×10⁻⁷ | `cce25b0696fd460463423a24fb820b14229332d4d0199461955ded22fbf8710f` |

原始证据为 `$LT_ROOT/runs/<上表目录>/preprocess.json` 和 `layouts.jsonl.gz`，四个文件的 SHA-256 已固定于 [EndpointReplay](../tests/test_reference_factor.py)。CPU 顺序摘要按工件依次拼接 `json.dumps(slot_info(slots), sort_keys=True).encode()` 后计算。

| 文件 | SHA-256 |
|---|---|
| configs/x4.json | `47035bc24599243071708376c9023194835e7f195a1c0f1cd728ee681bac954c` |
| lt/reference_factor.py | `c4b9923a21d732b7f85c044a4ca1ebd50b48dead1a06d496d0fa249c87fef4bb` |
| lt/reference_factor_audit.py | `30bad87c62de7690b69bf2c8da84644e1dd5db96ecf6528b0112969ab2a4791d` |
| tests/test_reference_factor.py | `7d52d6e5a4af0941bb157fd7873f1dcf7ab09fa9a6e00ddf0f6a5cfd37a2df17` |
| tests/test_reference_factor_audit.py | `9fd0ad3173059fe98416a11bd894c5eefb1f931fc6dae250f69fb98d8569798a` |

## 正式输出

2026-12-28，gpu41，local-measurement。[原始回答](../results/reference_factor.csv)、[并列诊断](../results/reference_factor_ties.csv)、[效应](../results/reference_factor_effects.csv)。S1-X4、S2-X4 与独立 CPU 核查完成。后者以 CPU 16–18 运行，保留 `$LT_ROOT/scores/reference-factor-audit-20261228T013658Z-gpu41-b313cd6f-fc83-4188-94b2-b78d0e13820e`。其中 `summary.json` SHA-256 为 `08b4524d5eeb01d01e50979b946a7541ba2c864784bd137abd00c82bbfff7d31`。000、111 对 X2 原图和仅参考上下翻转各 1,536 题全部重放，首符号、候选分数无变化。效应表取 `effects.csv` 中可见件的 loc、forced_loc、loc_gap、forced_margin、loc_alarm、vis、type、singles 及两类阴性的 alarm，保序保列。

| 仅替换参考使用处 | 实际定位 /192 | 去空首选 /192 | 实际三问 /192 | 定位变化的 Shapley 分摊，百分点 | 最高具体项相对无缺陷的分差分摊 |
|---|---:|---:|---:|---:|---:|
| 均使用原图 000 | 53 | 117 | 25 | — | — |
| 语言参考 100 | 48 | 115 | 24 | −2.0 [−3.5,−0.7] | −.069 |
| 选点 010 | 51 | 115 | 21 | −.7 [−3.7,2.3] | −.028 |
| map 001 | 46 | 115 | 21 | −3.6 [−5.7,−1.6] | −.120 |
| 三处均翻转 111 | 41 | 108 | 21 | 合计 −6.25 | 合计 −.217 |

左侧计数只比较每个具体输入，右侧使各因素按六种顺序依次加入后取平均，不能直接相加三个单独干预。真象限减最强具体对手的平均分差变化分摊分别为 −.011 [−.047,.026]、−.043 [−.119,.038]、−.049 [−.082,−.020]。无法据此断言选点本身没有影响。map 同时改变定位题的无缺陷竞争和方向排序。进一步用 [X5](../configs/x5.json) 拆 000→001，固定语言参考和选点，仅改变输入分数的三个组成部分。
