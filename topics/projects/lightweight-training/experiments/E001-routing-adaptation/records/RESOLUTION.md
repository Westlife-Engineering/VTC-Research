# 448 与 672 的分辨率对照预案

[预处理与网格](../lt/resolution.py) · [CPU 检查](../lt/resolution_check.py) · [单测](../tests/test_resolution.py) · [原始实验协议](../PLAN.md)

目标是区分三个问题。固定语言模型入口预算时，两张图同时从 448 提至 672 是否值得？在 672 网格内，待检图和参考图分别保留直接缩放的细节，哪一项起作用？观察到的变化有多少伴随报警倾向、选点或坐标改变？本次仅在 gpu41 上做 CPU 预研，未使用正式预测、封存组或外部题库。下文的质量假设和 GPU 接入尚未运行。

## 事前比较

沿用 A1-m512 同一末步和冻结宿主，单次请求只用每产品同机位原 seed 42 的首张正常支持。每个工件四问独立读图，沿用全词表首 token 及原始选项分数。不选图、不改题、不用掩码选点。所有路径从已验 SHA-256 的 1024² 原始 JPEG 独立转 RGB，用 Pillow BICUBIC。下表首字母表示待检图，第二字母表示正常参考。提示仍先参考后待检。

| 方案 | 待检图处理 | 参考图处理 | 每图原生视觉token | 语言入口待检 + 参考 |
| --- | --- | --- | ---: | ---: |
| base | 直达 448 | 直达 448 | 256 | 64 + 16 |
| LL | 448 再到 672 | 448 再到 672 | 576 | 64 + 16 |
| HL | 直达 672 | 448 再到 672 | 576 | 64 + 16 |
| LH | 448 再到 672 | 直达 672 | 576 | 64 + 16 |
| HH | 直达 672 | 直达 672 | 576 | 64 + 16 |

首轮建议用 dev1 的原 192 件，沿用全部工件以兼容评分器。五个独立输入配置，每个 Run 共用图像编码后分别评 wide 和 pool，均用同一套层位 `[16]`。wide 在第 16 块对每个待检子块求整张参考图的最佳匹配，再按每个视觉token 内最差子块的偏离排序。pool 均匀池化 8×8，支持均匀池化 4×4。pool 在同一网格内有固定布局，适于检查无选点改变时的读图差异。若只够测两组，优先 base 与 HH，结论仅限端到端配置。可在同一批加入 global 作为局部邻域诊断，单列报告。

- **主比较 HH−base**。假设更多细节有利于微小可见缺陷召回。主读数为 wide 的微小可见件实际 Yes 率，辅看全部可见、正常和不可见各自的实际 Yes 率，位置、类型、绑定的实际命中和屏蔽无缺陷后的具体项排名。可见且面积乘 400 小于 1024² 归微小。若召回与误报同升，且 Yes−No 的 AUROC、具体项排名和定位无改善，只报报警倾向移动。
- **固定 672 网格**。假设待检图的直接缩放更影响召回，参考图的直接缩放主要影响正常误报。报告 HL−LL、HH−LH 两个待检差，以及 LH−LL、HH−HL 两个参考差。差中差 HH−LH−HL+LL 检查两张图预处理是否相互影响。若混搭组误报升高，需检查正常纹理因滤波不一致造成的伪差异。LL−base 包含上采样、网格、视觉塔、位置编码及保留比例的共同影响。直达与二次重采样改变频谱、插值和对比度，无法把结果全部归因于缺陷新增细节。
- **确认与边界**。同工件重抽 2,000 次，seed 20261228，95% 百分位区间，报告分母、救回、丢失和保留件数。AUROC 用可见对正常、不可见、两者，分组配对后求差。按已有 PLAN 的 3 个百分点筛查，独立看 dev2 同方向和误报，若区间跨零保留不确定性。开发组已参与过其他探索，不作封存确认。比较支持图时，同一产品的工件共用支持，工件重抽仅反映这些给定支持条件下的波动。
- **解释选点**。同一网格报告每件 64 个待检视觉token 的交集、Jaccard、完整相同件数，按可见性分列。跨网格可把 16²、24² 都映到 48² 等面积细格作覆盖比较，分列原生保留比例；禁止把相同整数索引视作相同位置。若 wide 的改善只在选点大幅改变时出现，后续可在同网格锁定 LL 选点再换图，检查视觉内容和路由的贡献。

**预算敏感性**　固定绝对数时待检保留 25% 与 11.11%，参考保留 6.25% 与 2.78%。若要匹配保留比例，另测 672 的 144+36，实际共 180 个视觉token，不能与 64+16 合并声称同成本。两图均完整过塔，原生视觉token 数各增至 2.25 倍。wide 单参考的稠密子块相似度矩阵由 1024² 增至 2304²，元素数增至 5.0625 倍。以上是形状推算（estimate），不推断显存或延迟。分开记录读图、两图编码、搜索、语言输入与首答时间。固定 448 训练的适配器在 672 是跨分辨率迁移，不能推断在 672 重训的效果。

## 实现检查及接入

- [data.py](../lt/data.py) 的 `load_image` 校验原文件与尺寸。[host.py](../lt/host.py) 的 `Host.rgb/visual` 和 `Text.encode` 按一个共同 side 构造全图、每边 side/14 个块与 side/28 个合并格。模型配置为 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，Transformers 4.49.0。实查本地 `Qwen2VLImageProcessor._preprocess`、`Qwen2_5_VisionTransformerPretrainedModel.get_window_index/forward` 和 `Qwen2_5_VLForConditionalGeneration.get_rope_index`。官方处理器仍调用 smart_resize，两种输入都已对齐到 28，无额外尺寸变更。中间层特征须逆窗口排列一次，merger 输出已还原。每张图的 M-RoPE 文本计数推进 16 或 24，选择后保留原坐标。等长输入仍可能有位置效应。
- 上游 [E001 reshape](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/route.py) 固定边长分支同用 BICUBIC，resize 分支按原宽高比对齐。[E007 prepare](../../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/vision.py) 从实际 grid 读位置并独立核对窗口排列，允许传入显式缩放尺寸。这里只复用几何核验思路，维持当前双图模板和原支持。历史单图、正常库或计时校准不并表。
- [routes.py](../lt/routes.py) 的 `Routes` 强制两图同形。直接一张 448、一张 672 会同时违反 `Routes`、`Text.encode` 和 `Host.visual` 的假设。若后续真要节约参考编码成本，需要按图独立视觉网格与逆序、按图展开占位、显式矩形匹配和跨网格邻域。这里的 L 仍经过 672 视觉塔。global 的固定 ±1 格邻域在内部覆盖的边长由 3/16 降至 3/24，wide 的候选参考子块则由 1,024 增至 2,304。partition 固定 2×2 格，K=64 在 24² 会漏掉 80 个分区。pool 的参考每格从 4×4 变 6×6，待检每格从 2×2 变 3×3，都取左上角为锚点。
- **烟测阻断已复现**。[worker.smoke](../lt/worker.py) 强制 `detail` 取 64。[detail_layout](../lt/routes_detail.py) 在 24² 以 144 个基础瓦片起步，每次展开或合并改变 3，64 不可达。另建 672 烟测入口，只对实际参试路由验收，保留 PLAN 的原生重放、独立编码、首答、位置和批处理误差检查。不能把去除 Detail 的烟测算作 Detail 通过。[routes_action](../lt/routes_action.py)、[routes_merge](../lt/routes_merge.py)、[routes_learned](../lt/routes_learned.py)、[routes_map_extract](../lt/routes_map_extract.py)、[budget_curve](../lt/budget_curve.py)、[map_audit](../lt/map_audit.py)、[reference_score](../lt/reference_score.py) 含 448、16² 或 256 固定假设。R69 校准门限绑定网格和支持数，不直接沿用。
- [dispatch.materialize](../lt/dispatch.py) 默认 side=448 可覆写。原 `Host.features` 缓存键含 side、视角、图像 SHA、宿主与 taps，路径 `cache/vision-{side}`。原键无法区别两个 672 缩放链。新 `Resize.key` 保留原生键，仅为上采样另加处理版本与链。评估代理逐次重新编码，不读写视觉缓存。若将来接缓存，须在解析图片前确定链，分别校验 key、id、网格和摘要。原 `Host` 构造本身会创建缓存目录，本次 CPU 未实例化它。
- 以下为 **unverified** 接入片段，供后续独立 GPU 分支使用。分派配置必须显式消费 `resolution`，原 worker 会忽略额外字段。只为该入口传 `slots=[0]`、`ref_k=[16]`、`k=64`、`require_cache=False`。各臂保持 micro_eval 和题序，按原上限分片，全部工件回齐再评分。

```python
from .resolution import ResolutionHost

host = ResolutionHost(Host(c["side"], c["taps"]), c["resolution"])
# Use host.rgb_pair(row) for the two images in the native identity check.
# Archive host.trace(row) with each view before the unchanged evaluate call.
result = evaluate(host, rows, c, out, start)
```

沿用 [learn.evaluate](../lt/learn.py) 输出时，先按父 Run 单独验清单、权重、模式、图像链、选点、每题 M-RoPE 和预算。原始预测都叫 m512，同一路由跨 Run 合读会造成键冲突。验证后以模式作为比较别名，调用 [score_compare.compare](../lt/score_compare.py) 复用工件配对、差中差与误报统计，保留真实 adapter、父 Run 和哈希。

## CPU 自查与证据

gpu41，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加未提交增量，Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`。以下为 local-measurement。Python 3.10.18、PyTorch 2.4.1+cu121、Pillow 10.4.0。仅取 warm 的前四件及各自第一张训练参考，依次查 vis、type、loc、binding。五种缩放链均验原图、单张与双图处理后像素一致性、题面及选项、窗口顺序、全图和选点后 M-RoPE。真实处理器、官方坐标函数和 Host.pack 路径，使用合成的中间特征及零文本嵌入。没有加载模型权重、运行视觉塔前向或验证 GPU 数值。

| 每图输入 | 官方 grid | 112 像素窗口 | 两图都完整时四问总输入长度（各自独立） | 64+16 后四问输入长度 |
| --- | --- | ---: | --- | --- |
| 448 | 1×32×32 | 16 | 568 / 609 / 589 / 605 | 136 / 177 / 157 / 173 |
| 672 | 1×48×48 | 36 | 1208 / 1249 / 1229 / 1245 | 136 / 177 / 157 / 173 |

`$LT_ROOT/scores/resolution-cpu-v1/` 下 `preflight.log` 记录 Detail 报错及本地处理器类型。`20261227T224439Z.json` 存各组原始摘要、完整源文件路径及 SHA-256，文件 SHA-256 为 `2e5872a96cfbda147d68320395a66f1290a3543abab4cf310f1dfa6edaaf99ae`。`20261227T224527Z.tests.log` 五测通过。`20261227T224723Z.json` 重放时工作树中的 `lt/routes.py` 摘要发生变化，逐项核验只有该来源字段不同，窗口与所有检查结果完全相同。`20261227T224748Z.tests.log` 重跑五测仍通过。以下在 E001 目录重放，结果写入新时间戳文件。

```bash
source env.sh
out=$LT_ROOT/scores/resolution-cpu-v1
stamp=$(date -u +%Y%m%dT%H%M%SZ)
timeout 300 taskset -c 8-13 "$LT_PY" -B -m lt.resolution_check > "$out/$stamp.json" 2> "$out/$stamp.err"
timeout 300 taskset -c 8-13 "$LT_PY" -B -m unittest discover -s tests -p test_resolution.py -v 2>&1 | tee "$out/$stamp.tests.log"
```

## Z0 实图冒烟

[调度配置](../configs/z0-v0.json)与同一 train 工件的原生联合视觉、联合结果重放和逐图前向。下表均为 GPU41 的 local-measurement，具体输入摘要在各 Run 的 `identity.json`。五项的实际首个 token ID 在三条路径上相同。四项 672 条件的逐图和联合视觉嵌入逐位一致。448 原处理条件的嵌入有差异，最大绝对差 9.375，全词表逐图差 0.4375，候选差 0.25 刚好满足预先约定的逐图候选阈值。原生与联合结果重放的全词表最大绝对差按另一列判读。

|Run|首选 ID|联合重放最大差|逐图候选最大差|逐问与批处理最大差|下一步重载权重差|峰值分配 GiB|
|---|---:|---:|---:|---:|---:|---:|
|[448](../results/runs/20261227T232421Z-gpu41-67350ba081dc4db5abb4db6d20a18c62.json)|32|0.0625|0.25|0.125|0|18.22|
|[HH](../results/runs/20261227T232421Z-gpu41-fcf5c511b78e4da2ad65c3ae8357452f.json)|33|0.0625|0|0.125|0|18.24|
|[LL](../results/runs/20261227T232421Z-gpu41-5ee998aaddaf4fb6a65f62635413afbc.json)|33|0.03125|0|0.125|0|18.24|
|[HL](../results/runs/20261227T232421Z-gpu41-d11e054d066f448682ca4e0335f85e4a.json)|33|0.03125|0|0.125|0|18.24|
|[LH](../results/runs/20261227T232421Z-gpu41-50d270a327a04c489e3acdd4c299feea.json)|33|0.03125|0|0.125|0|18.24|

首选 ID 随分辨率改变仅为单样本观察。进入 [Z1](../configs/z1.json) 时继续使用同一 image processor、独立逐图编码和同一题单。比较 HH 与 LL，再交叉看仅待检图和仅参考图变化。448 原设置兼有网格、坐标和编码差异，只作系统参照。
