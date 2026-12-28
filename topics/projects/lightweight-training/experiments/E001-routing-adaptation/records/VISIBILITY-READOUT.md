# N2　同一正常参考能否读出比偏离峰更好的可见性信号

2026-12-28，gpu41，Tier 3 CPU。[实现](../lt/visibility_readout.py) · [单测](../tests/test_visibility_readout.py) · [W1 象限读出](SPATIAL-READOUT.md)

**workspace-inference**　优先保留两格峰值的单变量读出作下游对照。固定产品、机位、首参考时，加入背景、形状、图内稀有度、近邻匹配和合并特征，没有可靠超过这一基线。若后续把标量写入冻结视觉token Adapter，应另测回答是否随标量变化。本次未改变选点或语言模型输入，不能据此推断问答收益。

## 训练边界与预设

**local-measurement**　只读 Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 的 route 768 件及其同产品同机位首参考。448² 的 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5` 冻结缓存，16 层和 merger 的 z 覆盖 768 张查询、120 张首参考。8/16/24 三层缓存只有 192、119 张，未使用。全程不读取掩码、像素或其他面板，拟合标签仅为 vis 题的 Yes/No。类别、机位、工件名、视角及参考身份只供配对、分折与来源核验。

- 每产品 32 件，按 `SHA256("n2/20261228/"+产品名)` 升序轮流分成六折。每折用 20 产品的 640 件训练，另 4 产品的 128 件计分，同产品支持随折隔离。另一套分组将种子换成 42。两套重复使用同一批工件，不挑有利切法。每折单独以训练均值和标准差标准化，截在 ±6，优化二元交叉熵之和加 4‖β‖²，截距不罚。未搜索正则系数或用留出产品重校准。
- **peak，1 维。** 沿用 [wide](../lt/routes_map.py) 的 16 层偏离。每个查询子块与同一参考全部 1,024 个子块作余弦匹配，取 1 减最大相似度。每父格取四子块最大偏离，整图取 256 格中前两格均值。另保留原始峰值减第 231 小格值、除同一背景值的无训练排序。
- **shape，10 维。** 在峰值外加入中位数、背景高分位、峰值对比度、稳健归一化峰值、第一与第三格之差、最强八邻接双格均值、偏离权重的平方和、最大象限权重及前两象限的峰差。偏离权重为 softmax(32d)，不提供象限编号。
- **match，18 维。** 加入 z 的最近参考偏离前两格均值、按 d 加权的 z 偏离和图内中秩。每格最偏离子块再取同格以外图内稀有度、相对参考侧反向匹配的偏离余量、参考前两近邻分差、首选参考子块复用次数的对数和互为最近邻标志，均按 d 加权。`shift` 用同一 match 头，仅将新增空间统计的权重循环平移 (8,8) 格；不重拟合。

## 留产品结果

**local-measurement**　每个满足条件的可见件与阴性件配一次，分差相同计半胜。下表的差是 match 减 peak。24 个产品整块配对重抽 2,000 次，固定折外预测，给出 2.5% 和 97.5% 分位。配对可复用工件，按对加权，同产品对只按该产品的抽中次数计。没有重训各折或校正多重比较。

| 分组 | 匹配阴性 | 对数 | peak | shape | match | 差与区间 |
|---|---|---:|---:|---:|---:|---:|
| 主 | 正常 | 572 | .8252 | .8077 | .8217 | −.0035 [−.0281,.0190] |
| 主 | 不可见 | 599 | .7262 | .7295 | .7229 | −.0033 [−.0325,.0262] |
| 42 | 正常 | 572 | .8252 | .8147 | .8357 | +.0105 [−.0189,.0364] |
| 42 | 不可见 | 599 | .7262 | .7145 | .7078 | −.0184 [−.0474,.0100] |

- 正常对覆盖 99 个产品机位、325 个可见件与 183 个正常件。不可见对覆盖 90 个产品机位、298 个可见件与 180 个不可见件。两种分组下，原始峰值与其单变量概率在全部同机位对上排序相同。主分组 match 对正常救回 22 对、丢失 24 对，对不可见救回 35 对、丢失 37 对。六个留出组合里，不可见差由 −.042 到 +.093，正向仅两折。主分组两种无训练背景修正的正常排序为 .7080、.6346，不可见为 .7245、.7112。
- 放宽到同一留出折，主分组 match 减 peak 对正常、不可见分别 +.0084、+.0076，均跨零。全部折外分数直接混排则为 +.0109、+.0075，含不同拟合头的尺度差。原始峰值混排为 .7882、.7222，match 为 .7968、.7260。跨产品排序不能替代同产品同机位检验。
- 错位后的同机位排序为 .7797、.6895。match 减错位分别为 +.0420 [−.0019,.0836]、+.0334 [−.0222,.0857]。错位还令平均预测概率从 .506 降到 .233，干预偏离拟合分布，不能单凭错位退化归因为学会局部对应。
- 768 件中可见占 1/2，正常和不可见各占 1/4。主分组 peak、shape、match 的折外 Brier 分数为 .2037、.2006、.2004，对数损失 .5974、.5880、.5931，10 个等宽概率箱按样本加权的绝对校准误差 .0630、.0465、.0378。match 减 peak 的 Brier 差 −.0033 [−.0134,.0071]，对数损失差 −.0043 [−.0313,.0253]。match 对正常、不可见、可见的平均概率分别为 .366、.425、.616。概率对应这批训练题的构成，不能直接换算现场误报率。

## 发布接口与重放

发布头使用全部 route 工件重新拟合。以上只报折外预测。单参考 Routes 在选择视觉token 前后都可调用，不传工件标签或坐标清单。已有 wide 时 peak 和 shape 复用其偏离。match 另算第 16 层和 z 的相似度并有设备回传，未测 GPU 数值或开销。

```python
from lt.locks import ROOT
from lt.visibility_readout import load_head, readout

folder = ROOT / "scores/visibility-readout-20261228T023830Z-gpu41-9dd8872c-a83e-448e-87df-8bbd453484c5"
sha = "8d488b9754ce7e50dfcee1313431b09109b36450f66cf3ed0e74bc05d9e3054e"
head = load_head(folder / "heads.json", sha, "peak")  # peak, shape, match
log_odds, probability = readout(routes, head)
```

主证据目录同上。`plan.md` 为读取分数前的设计，SHA-256 `d854bb3c169f38f9c8368162270e824a5a74b75d706397e8b5ff0fb7c4e41474`。`summary.json` SHA-256 `6ceffd408c1ca5f59720f23166399d4765236b840c192ec16a42b4a2a8d753bf`，含脚本、输入、拟合和输出摘要。route 清单 SHA-256 `0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a`。`coverage.log` 为缓存覆盖，`inputs.jsonl` 逐件保留输入缓存键和哈希。`auc.csv`、`delta.csv`、`folds.csv`、`oof.csv`、`probability.csv`、`bins.csv` 保存排序、差值、留出组合、折外连续分数和概率统计。`check.py` 按折重算标准化和梯度、逐对胜负和概率误差区间，见 `check.log`。

初次提取使用同目录保存的 `extract_source.py` 版本，直接调用 `extract(out,panel())`，随后用模块入口 train、score。完整命令在 `$LT_ROOT/scores/visibility-readout-20261228T024239Z-gpu41-124cd057-6d39-4edb-9839-36a6b3768f0c` 重放，15 个输入记录、权重和输出表均逐字节一致，见主目录 `replay.log`。两次 summary 含不同命令路径。六项 CPU 测试通过，含每产品取首件重放三套发布头、留出标签隔离和产品配对权重，见 `tests.log`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export N2="$LT_ROOT/scores/visibility-readout-20261228T023830Z-gpu41-9dd8872c-a83e-448e-87df-8bbd453484c5"
rep="$LT_ROOT/scores/visibility-readout-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
for phase in extract train score; do
  timeout 1450 taskset -c 16-18 "$LT_PY" -B -u -m lt.visibility_readout "$phase" "$rep"
done
cmp "$N2/heads.json" "$rep/heads.json"
N2_REPLAY=1 timeout 1450 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p test_visibility_readout.py -v
timeout 200 taskset -c 16-18 "$LT_PY" -B "$N2/check.py"
```
