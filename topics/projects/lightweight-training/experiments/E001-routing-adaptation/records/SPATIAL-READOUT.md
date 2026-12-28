# W1 · 固定 wide 位置的四象限读出

2026-12-28 · gpu41 · Tier 3 CPU。[代码](../lt/spatial_readout.py) · [测试](../tests/test_spatial_readout.py) · [门控与类型](CONTEXT-TYPE.md) · [原始 wide](MAP.md)

**先检验无需拟合的象限偏离质量，再检验加入每格中层内容的共享读出。** 固定 wide 原坐标和选点，迁移到训练区另一批留出产品时，K64 的共享读出相对最高峰多定位正确 33/576，四折均增加。进一步要求同缺陷类别、相近面积后，同品同机位的两件方位指派改善消失。正常图也常有很集中的象限偏离。当前证据只支持把这些读出用于检验模型是否利用方位信息。语言模型答题、报警工作点和 GPU 时延均未测。

## 口径与代价

**数据和监督。** 使用固定 Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`、Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`、448²、块 16、同产品同机位首张正常参考。只读训练区 route、warm、tune，三份共 1,920 个互斥工件。先冻结所有视觉输入，再按既有四折每次用 route 的 18 产品 576 件拟合。仅用 vis 和 loc 训练题，含 288 件可见。每折预测另 6 产品的 route 192 件及 warm+tune 288 件。支持工件随产品隔离，两个预测批次工件不同，但共用产品、机位及参考，不能当作独立重复。冻结预测后才用汇总面积、类型与不可见状态评分。未读像素掩码、开发或其他题单。

**象限和歧义。** 沿用 [制题规则](../lt/data_build.py) 的 `mask_counts` 和 `labels`。从原图左上角向右、向下，以 512 像素边界分四区。主象限为原 PNG 前景像素数最多且占比至少 60% 的区域，无明确主象限的可见图已在制题时排除。16×16 网格的界线是 x=8、y=8，象限顺序为左上、右上、左下、右下，分数相同取先者。签名中的 `ambiguous` 表示占比在 [60%,80%)，仍有唯一标签。可见、正常、异常件当前视角不可见分母分别为 route 384/192/192，warm+tune 576/288/288。微小取 1–1,048 像素，两批分别 192、288 件。

**视觉预算。** 参考固定 16 个视觉token，待检 K=16 或 64 个，读取原格坐标、wide 偏离 d 与原 map 已有的全图中位数、稳健尺度。需要内容时读取每个已选位置的原 merger 向量 z，或格内与正常支持最不相似子块的第 16 层单位向量 q。沿用 [B6](CONTEXT-TYPE.md) 的 g=exp(32(d−max d))，全图已选位置统一归一到和为 1。无补点、无新增视觉token。

## 无拟合对照与共享读出

- `peak` 各区最大偏离，报警沿用全图最高两格均值。`pair` 取各区最高两格均值，缺项或缺区用全图中位数补齐。`mass` 取各区 log Σ exp(32d) / 32，下限为全图中位数。它在位置上等价于比较门控质量。`contrast` 减第二强区得分，不改变方位排序，但图级分数只剩领先差。`relative` 用全图中位数和 MAD 标准化峰值。
- `centroid` 用门控质量加权原格中心，按坐标正负决定方位。`excess` 取各区高于中位数的偏离增量的二范数。`neighbor` 与最强相邻已选格偏离平均，邻居允许跨象限。迁移 K64 有 73 件在此读出下并列，其他主要方法无并列。`roll` 把 d 沿已选光栅顺序平移 K/2，保持图级最高两格均值。除特别说明，报警取最强区得分。
- `shape` 把八种方位分数、门控质量占比、选点占比、全图最高两格均值、中位数和尺度组成每区 13 维输入。`q` 对各区子块单位向量按全图门控份额求和。`shape_q` 合并两块，`shape_z` 改用归一化 z，`shape_roll` 只把 q 沿已选顺序平移 K/2 后再按原门控池化。
- 四区共享同一仿射读出，目标为该图可见且该区为真值，阴性四区目标均为 0。每个 K 分别在训练折居中，标量逐维标准化再除 √13，向量除训练均方范数的平方根，每块再除块数平方根。平方损失求和，岭系数 1，截距不惩罚。无产品、机位或象限编号参数。每个 K 的 shape、shape_q、shape_z 含截距分别为 14、1,294、3,598 个系数。分数可为负，不按概率解读。

## 训练区结果（local-measurement）

下表均为 K64。前两列为可见定位正确数。其余列来自 warm+tune 留出产品，正常和不可见 AUROC 分别以可见为阳性，在折内计算再等权。正常尾部只比较各折得分最高的 8/72 件正常图。异象限指派取同产品、同机位、同参考、真实象限不同的 952 个无序对，涉及 558 件，比较原指派总分与互换两个真值后的总分，同分给半。评分使用两个真值作为候选，任务比单图四选一容易。每个工件可进入多对。

| 读出 | route /384 | 迁移 /576 | 微小 /288 | 异象限指派 | 正常 AUROC | 正常尾部 | 不可见 AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| peak | 260 | 385 | 175 | .891 | .805 | .327 | .721 |
| pair | 254 | 401 | 179 | .897 | .800 | .315 | .721 |
| mass | 261 | 394 | 177 | .903 | .802 | .290 | .723 |
| centroid | 246 | 381 | 177 | .837 | .569 | .042 | .557 |
| excess | 232 | 348 | 143 | .890 | .621 | .103 | .613 |
| neighbor | 257 | 383 | 174 | .887 | .801 | .321 | .727 |
| contrast | 261 | 394 | 177 | .903 | .641 | .214 | .654 |
| relative | 260 | 385 | 175 | .894 | .560 | .167 | .620 |
| roll | 60 | 94 | 55 | .401 | .805 | .327 | .721 |
| shape | 261 | 397 | 181 | .894 | .742 | .323 | .730 |
| q | 270 | 411 | 188 | .900 | .774 | .374 | .750 |
| **shape_q** | **275** | **418** | **197** | **.920** | .803 | .406 | .770 |
| shape_z | 270 | 406 | 186 | .909 | .790 | .447 | .748 |
| shape_roll | 260 | 394 | 178 | .881 | .683 | .253 | .633 |

- K16 的 peak、mass、shape_q、shape_z 在 route 分别对 260、262、276、269，迁移分别 385、394、420、403。shape_q 的微小定位 195/288，异象限指派 .914，正常与不可见 AUROC .803/.765。K16 与 K64 使用相同题目，不能把相近的两个结果当成两次独立复验。
- K64 迁移时 shape_q 相对 peak 救 48 丢 15，净 +5.73 个百分点 [2.26,9.03]。四折正确数由 96/92/100/97 至 100/102/105/111，各折 144 件。24 产品中 14 升、6 平、4 降。左上、右上、左下、右下召回从 .625/.616/.688/.739 至 .721/.712/.702/.765。跨区缺陷 86→91/142，占比低于 80% 的 36→38/73。相对 shape_z 救 41 丢 29，+2.08 [−1.56,5.56]。原 z 已经是强对照。
- 同机位异象限指派，shape_q 相对 peak 多对 59、少对 31，+2.94 [0.50,5.81]。若限相同缺陷类型，只剩 277 对，+1.08 [−2.71,5.44]。再限面积比 ≤2，142 对中两者均 .866，7 对新增、7 对丢失，区间 [−6.20,5.98]。mass 为 .873。说明方位信号本身较强，更复杂的读出仍可能借助缺陷类别与位置相关性。
- **正常图同样会指向某处。** 迁移 K64 的最强与次强 mass 分差超过 log(4)/32 时，可见 350/576、正常 109/288、不可见 106/288。可见其中 289 件主象限正确。质量集中可以伴随正确定位，也大量出现在阴性中。若只取领先差作报警，正常 AUROC 从 .802 降至 .641。固定图级分数只翻动 d 的 roll，报警完全不变，定位却从 peak 的 385 降至 94。
- shape_q 对 peak 的正常 AUROC 差约 −.002 [−.064,.052]，正常尾部约 +.079 [−.093,.163]，不可见 AUROC 约 +.049 [.007,.086]。另只比较同产品机位的 1,359 个可见对正常和 1,438 个可见对不可见配对，shape_q 的胜率 .806/.777，peak 为 .808/.750。最难正常件排序优势不确定。
- 定位和配对按产品整块重抽，AUROC 在折内整产品重抽并重排困难负例。均为 2,000 次，种子 20261228，95% 百分位区间。未重拟合、未校正多方法筛选，子组分析属探索性。

## 注入建议（workspace-inference）

```python
from lt.spatial_readout import load_head, readout

loc, alarm = readout(pair, slot, "mass")
head = load_head(path, sha, len(slot["idx"]), "shape_q")
loc, alarm = readout(pair, slot, "shape_q", head)
```

slot 为原始 wide 单待检槽，返回四个原序象限分数及一个图级标量。发布的 `heads.npz` 使用 route 全部 768 件的 vis 和 384 件可见 loc 题，有额外监督。上表只用跨折预测，未用发布权重评分。当前 API 为研究用只读计算，可保留原 map 和原内容。建议对定位分数先减四区均值并独立保留报警标量，按原坐标向每个已选位置写所属象限的相对值。最有判别力的反证是同一训练终点仅翻转左右或上下的四区得分，保持图级标量、选择、门控、原视觉向量和坐标固定。另做关断空间分量与同量常数对照。若定位正确变化来自放弃无缺陷而去空象限不跟随轴向，应降低对位置绑定的解释。K16 的 route 有 166/768 件缺至少一个象限的视觉token，真象限恰好缺失 2/384。迁移数据有 305/1,152 件缺区，其中 169/576 为可见件，真象限缺失 9/576。K64 两批各只有 3 件缺区，可见件真象限均有位置可写。

## 复验

gpu41 AMD EPYC 7742，CPU 20–23，CUDA 隐藏。六项测试通过，含坐标方向、缺区、同图镜像下的网格读出变换、标签隔离。每产品取 route 首件冻结缓存，14 种读出 × 两档预算逐项与离线特征及发布系数复算结果相同。现有 wide 已求出时，CPU 单次中位时间 K16/K64 的 mass 约 .34/.38 ms，shape_q 约 4.75/7.65 ms。无预热、固定顺序，仅估算接口开销。shape_q 当前重新计算所选子块与全部正常子块的相似度，包含设备回传路径，未测 GPU。

原始目录 `$LT_ROOT/scores/spatial-readout-20261228T002148Z-gpu41-b6a5dfda-1300-40cb-aa44-f437236a1c9e`。训练区清单摘要由 `lt.context_type.SHA` 限定。`locked.json` 含三份清单、特征、缓存履历、读出、权重的摘要。`extract.py`、`train.py` 直接调用模块同名函数。实际命令如下。未重跑定标，若需另行复验，模块入口也提供 `extract`、`train`、`score` 三阶段，使用新目录保护原证据。

```bash
source env.sh
d="$LT_ROOT/scores/spatial-readout-20261228T002148Z-gpu41-b6a5dfda-1300-40cb-aa44-f437236a1c9e"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TMPDIR="$d/tmp"
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/extract.py"
timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/train.py"
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.spatial_readout "$d" score
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_spatial_readout.py -v
for name in activation replay same-type auc missing
do
  timeout 1450 taskset -c 20-23 "$LT_PY" -B "$d/$name.py"
done
```

| 文件 | SHA-256 |
|---|---|
| lt/spatial_readout.py | `1e0e1d650543bf15339f859b9baa44a4bec06248673b5d22e64673b46d0ced51` |
| tests/test_spatial_readout.py | `b8c1e3392a35d819044148ea0b2b181f0517da289b69d4b0fb9a3cbd4b95525f` |
| locked.json | `6f3bcf253d0f01bd1ccb08750a344d4c01db3fd20c9c6545906993815d207633` |
| heads.npz | `7d48de5e037b5c58461236d22ff1edb00e92bde9eb0172afbfd8abd35c233c0a` |
| metrics.json | `9f6294deada57d41151490a38af55588459994f84da2f4b50b477965f405015d` |
| activation.json | `ac04ed7a5ca99146144969c68a2a5ae92394720fb242bfef7a705802be0f0c6c` |
| same-type.log | `d6248a28bd0daa1e9ac81fe9c4ebd4e4a5cb3fb1400d795f6be1524b4c3f022c` |
| auc.log | `ce09753cc52feed515040bc7b5a3b9d6f833590df5ffd1b3107f839b0625a871` |
| tests.log | `33b5fd2dbf60afed82e3d53f315f82c35d3acd28cc13bc9dd3cd26450d318201` |
| replay.log | `ea01c57e1a778e6dd94ea65be5f449ed41d9e88119480a79de7fefb767800cf7` |
| missing.log | `10d53c6490f3f4b8afe5d8f77346a7af03f3ea336129024842a97e3986079840` |

## 接入语言模型的对照

2026-12-28，gpu41。[W1 训练](../configs/w1.json)以同一 A1-m512 为起点，冻结原有 3.67M 网络。新增 map 的 463,488 个参数和象限内容的 229,632 个参数，共 693,120 个。参考 16 个视觉token，wide 原位 64 个。只用 tune 的 384 件、48 步、三道单问，复用已锁定的[象限读出与标准化](../lt/quadrant_signal.py)。全图共享与局部分配另列。象限质量归一化后再写入，不能由此保证最终报警率固定。

**local-measurement**　未加入方位内容的 w1_null 训练终点与 E1-map 的共同 8 组参数逐元素相同，新增 content_up 的 3584×64 个权值全零，两者训练 CE 均为 1.0147234496107558。下投影的 256 个非零参数保留初始化。训练流包括了新增读出说明，流摘要不同，后续另核实际重放。证据在两份登记的 `step-00048.pt` 及 `result.json`。

```bash
source env.sh
CUDA_VISIBLE_DEVICES='' "$LT_PY" -B - <<'PY'
from lt.records import labels,read
import torch
dirs=labels("E1-map","W1-w1_null")
a,b=[torch.load(d/"step-00048.pt",map_location="cpu",weights_only=False)["weights"] for d in dirs]
assert len(a)==8 and all(torch.equal(v,b[k]) for k,v in a.items())
assert b["content_up.weight"].count_nonzero()==0
assert len({read(d/"result.json")["mean_ce"] for d in dirs})==1
PY
```

## W1 开发端重放与分差

2026-12-28，local-measurement，[专项](../configs/w1.json)、[开发](../configs/w1-dev.json)、[实际](../results/quadrant_signal.csv)、[并列](../results/quadrant_signal_ties.csv)、[分差](../results/quadrant_signal_response.csv)。S1-W1、S2-W1。[按产品配对复核](ATTRIBUTE-RESPONSE.md)基线 e1_map，输出 `$LT_ROOT/scores/attribute-response-w1-20261228T013535Z-gpu41-116e7857-9096-4e56-99e2-2ff85fd7bc64`，summary.json SHA-256 `b3a100707975ac4e25e20d325cec97ebaf58590f4ce8225f0dfb1f9f0e0bb6f1`。原 W1 未单独存 map 字节摘要。下列检查只剔除两种接口各自的新增特征和说明字段，保留选点、原始向量、参考和位置，检查 384 件以及 1,536 道题的输入和答案，含候选 logits。全部一致。

```python
from lt.records import *
import gzip
a,b=labels("E1-dev-map","W1-dev-w1_null")
def qvals(p):
 return [{k:v for k,v in x.items() if k not in ("run_id","layout_id","adapter")} for x in map(json.loads,(p/'pred.jsonl').open()) if x['route']=='wide']
def layout(p):
 for x in map(json.loads,gzip.open(p/'layouts.jsonl.gz','rt')):
    if x['route']!='wide':continue
    del x['id']
    for s in x['slots']:
        s.pop("meta",None)
        s.pop("extra_sha256",None)
        s.pop("adapted_sha256",None)
    yield x
x,y=qvals(a),qvals(b)
assert len(x)==len(y)==1536 and x==y
u,v=list(layout(a)),list(layout(b))
assert len(u)==len(v)==384 and u==v
print(len(x),len(u),'exact')
```

shape_q_local 相对 E1-map，实际定位 28/25→34/26，去空后真象限唯一最高 114→121，真象限相对最强具体对手分差平均增加 .154 [.092,.213]，74 对异象限两图的分差之和平均增加 .404 [.253,.552]，正确方向 58→61，两图都唯一正确仍 27。mass_local 的对应分差也增加 .087 [.033,.137] 和 .194 [.086,.309]，实际定位却是 32/21。两者去空定位均为 121 件，前者去空类型与方位联合 52，后者 55，基线 54。提高真象限分差不保证联合识别更多。

[同一冻结读出在方向对错时的作用](QUADRANT-FOLLOW.md)需同权重关断及置换；[系数](SPATIAL-RELIABILITY.md)只用训练角色拟合和核验。
