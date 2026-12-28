# Z2　冻结视觉表示中的位置读出

## 事前方案

2026-12-28，gpu41，Tier 3 CPU。问题来自 [Z2](TILE-AUDIT.md) 开发定位观察。本次只测位置能否由整图训练的单点线性读出恢复。语言模型是否使用了这些信息、分块后重训能否恢复以及视觉上下文本身的作用均不在本次可识别范围内。

- 训练只用 route 的整图 448² 查询缓存，四折沿用 MAP 产品分组，每头排除本折 6 个产品。每个产品 32 件，每件取 32 个视觉token，各象限相同 8 个块内位置。以种子 20261228 固定抽样，每产品每个整图位置恰好出现四次，每次取不同的一个 H16 子块。标签只有已知网格坐标。每头 18 产品共 18432 点，训练后冻结。
- z 与单子块 H16 分开。逐点 L2 归一化，带截距岭回归，固定损失为训练点的平方误差和加系数平方和，截距无惩罚。主目标为 16×16 父格的 x、y 中心坐标，归一至 [−1,1]。H16 同时读出 2×2 子块左右、上下符号。不给读出器图像身份、文字、视觉token 顺序、缺陷或坐标输入。
- 评价只用 dev1、dev2 的 Z2 查询缓存，同图同位置 whole 与 tile 全点配对。另将 z 先按固定 2×2 取 BF16 池化结果再套同一头。令 G 为整图归一中心，L 为在各块内部重新归一的中心，B 为所属区块的左右与上下符号。每轴 G=(B+L)/2。若按绝对序号重置到左上角，预期 R=(L−1)/2。分别报误差与方向，拆出预测对 B 和 L 的线性斜率与截距。整图编码对应 B、L 各 0.5，块内归一对应 0 和 1，绝对编号重置对应 0 和 0.5 并有 −0.5 截距。
- 主检验为 tile 相对 whole 的 B 系数变化、G 与 L 的误差偏好是否翻转。报告同图误差、坐标轴、子块方向、跨产品与正常件，并排除每块一圈外缘。附保留局部纹理位置、仅交换区块身份的错位对照。先逐图平均，按产品配对重抽 10000 次，种子 20261228。不使用缺陷掩码或模型预测训练或选型。

## CPU 读出锁包

[拟合](../lt/coordinate_probe.py) · [导出](../lt/coordinate_probe_heads.py) · [Z2 重放](../lt/coordinate_probe_replay.py) · [评分](../lt/coordinate_probe_score.py) · [单测](../tests/test_coordinate_probe.py)

后续干预用全 route 的 z 为主头。四个留产品头用于敏感性分析，H16 仅供诊断。本记录所有开发结果仅使用四折留产品头。全量头在读数完成后用相同 route 抽样与损失拟合，无开发特征或标签参与拟合。

```python
from lt.locks import ROOT
from lt.coordinate_probe import coordinates
from lt.coordinate_probe_heads import load_head

out = ROOT / "scores/coordinate-probe-f8f9ee3b-045b-4292-8fa3-01811ec38cd2"
sha = "a8c3d4b379ea47d86195f7448bfffad4972c3844b6a618d16f3ea1b33dc4777a"
h = load_head(out / "coordinate_heads.npz", sha, "z", fold=None)
grid = coordinates(16)
```

- `fold=None` 用 24 个产品、24576 点。`fold=0..3` 对应 `train.json` 的产品分组，使用其余 18 产品的 18432 点。数据为 CPU NumPy float64，按只读缓存对待。z 的输入宽 D=3584、目标宽 T=2。H16 输入单个子块，D=1280、T=4。
- `coordinates(n)` 接受 16 或 8。位置 i 的两个分量依次为向右 x=i%n、向下 y=i//n。令 u 为任一分量，则 G=2(u+0.5)/n−1，B=sign(G)，L=4((u mod (n/2))+0.5)/n−1，R=(L−1)/2。形状均为 [n²,2]。未池化用 n=16 的真实原图索引。按 2×2 池化后用 n=8 的组序，避免误用组首位置。`swap` 保持 L 同时把 B 的两轴反号。H16 子块从左上至右下按光栅顺序，前两目标为父格 G，后两目标为子块 x/y 符号 −1 或 +1。
- 输入 x 为单个冻结视觉token 的原始 merger 向量。先 `F.normalize(x.float(),dim=-1)` 得到单位向量 v，再用 float64 算 `v @ weight + bias`。`weight` 为 [D,T]，`bias` 为 [T]。没有逐通道标准化、去图均值或额外的特征分支。固定池化先将 2×2 内原始 z 转 FP32 均值并回写 BF16，再归一化和读出。
- `unit_mean[D]` 和 `cell_mean[256,D]` 是单位特征的训练均值和父格条件均值，均值本身未经二次归一化。每格全头 96 点、折头 72 点。`slope_G`、`slope_B`、`slope_L` 均为 [D,2]，分别是格均值 M 对对应中心化坐标 A 各轴的无截距斜率 `M.T @ A / (A*A).sum(0)`。`contrast_G/B/L` 分别为每轴正半区格均值减负半区格均值，形状 [D,2]。contrast_G 与 contrast_B 相同。格均值与对比方向可以包含产品构图、物体和背景的共变。
- `dual[D,T] = weight @ inv(weight.T @ weight)`。在归一后线性空间加 `delta_xy @ dual.T` 使解码恰改变 delta_xy，且欧氏改变量最小。全量 z 的 x/y 两个对偶向量范数为 .05140、.07936。训练格均值在两轴的区块斜率 `diag(slope_B.T @ weight)` 为 .3285、.4245，块内斜率 .3061、.4511。两轴幅度有别，等坐标变化量不保证等特征扰动。若回乘原范数、重新归一化或量化，必须实测实际读出位移和扰动范数。此处未改宿主，也未做因果干预。

## 位置读出结果

**workspace-inference**　同一整图探针在分块后的 z 上主要读到块内相对位置，原图象限在这一读出下接近均衡猜测。H16 也发生折叠，同时保留部分区块信息。坐标恢复可作为固定选点和语言端 M-RoPE 的后续干预。没有证据表明所有原位置线索都被消除，也无法由此断定原模型用到了同一方向。

**local-measurement**　dev1 和 dev2 共 384 件，每图取齐 256 个 z、64 个固定池化后 z 或 1024 个 H16 子块。每种特征只用一个留产品头，whole→tile 为同图同原位置。G、L 象限命中要求 x/y 符号同时正确，等于零算错。此处“象限”是给定位置所在的网格象限，与问答中的缺陷定位正确率分开。

| 特征 | G 象限 | L 象限 | G 均方误差 | L 均方误差 | R 均方误差 | 同位置预测变化均方 |
| --- | --- | --- | --- | --- | --- | ---: |
| z | .7457→.2505 | .3528→.6964 | .0968→.3142 | .3321→.1289 | .4546→.4017 | .2410 |
| 固定池化 z | .8205→.2537 | .3400→.7699 | .0657→.3138 | .3530→.0914 | .5212→.4373 | .2897 |
| H16 | .8386→.3837 | .3286→.6770 | .0504→.1878 | .3358→.1237 | .4759→.3155 | .1301 |

每图对两轴分别拟合读出值与 B、L 的斜率，网格均衡且两项正交。下表取两轴均值。偏好 P 为 L 均方误差减 G 均方误差，正值偏向原图。区间为同一批产品的配对差 95% 百分位区间，有放回抽 24 产品并保留工件分母，不重拟合。

| 特征 | B 斜率 | B 变化区间 | L 斜率 | P | P 变化区间 |
| --- | --- | --- | --- | --- | --- |
| z | .3580→.0140 | [−.3561,−.3321] | .3621→.5954 | .2353→−.1853 | [−.4339,−.4073] |
| 固定池化 z | .4483→.0230 | [−.4408,−.4091] | .4654→.7354 | .2872→−.2224 | [−.5266,−.4920] |
| H16 | .4221→.1309 | [−.2986,−.2836] | .4045→.5821 | .2854→−.0640 | [−.3580,−.3405] |

- 24 个产品中，三种特征各自的产品平均 P 全部由正转负。固定池化 z 在 dev1、dev2 上的 G 象限命中分别 .8188→.2542 和 .8222→.2533。96 件正常工件为 .8158→.2529。每个 4×4 池化区去一圈边界，仅看四区内部共 16 个位置，G 为 .9141→.2808，L 为 .2749→.5817。未池化 z 的内部 P 为 .1783→−.1989，H16 为 .2362→−.0643。删边无法消除上下文中传播的边界信息。
- 固定池化 z 对原图左右、上下的符号命中分别 .8798→.5037、.9329→.5201，块内左右、上下为 .5894→.8540、.5663→.9002。tile 截距 x/y 为 +.0490、+.1520，与绝对编号归零的 −.5、−.5 有明显距离。H16 子块自身 2×2 方向命中 .5387→.5188，下降幅度远小于全局象限。
- `swap` 对照的误差增量等于 B 斜率的两倍，属于同一证据。`folded_shift` 是同位置预测改变量在 L−G 上的投影系数，z、固定池化 z、H16 分别 .633、.777、.526。`closer_to_L` 仅统计变化与 L−G 同号的单轴比例，可能越过目标，不能解释为绝对误差必然减少。
- 全部结果描述单点线性可解码性。卷积或注意力边界、相对位置、产品构图与拍摄背景都可能携带坐标线索。分块同时减少全图上下文并引入新边界。全局误差与块内误差翻转的稳定性支持进一步干预，不能单独解释语言模型的定位损失。

## 证据与重放

目录见上方 `out`。gpu41，CPU 8–11，4 线程，空 CUDA。Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde` 自定义训练与已开放 dev1、dev2。Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`。沿用 [Z2](TILE-VIEWS.md) 的 448² 输入。逐张核对八个已登记 Z2 作业对应的缓存键及 BF16 张量摘要，来源为 `$LT_ROOT/scores/tile-audit-20261228T015819Z-gpu41-2b0b9381-aa44-49fc-a6a5-2f0374d96aa0` 下 `summary.json` 和 `cache.csv`。本次未读其他开发面板或封存数据。

- `plan.md` 为开头事前方案，SHA256 `009afa9eaad7e7c3fc848422e8a88fd843fe2a1cb68edc2b44ca51c2d9f4e6d3`。`train.json` 记录抽样证据、输入锁、产品分组与拟合代码摘要。`heads.npz` 只包含八个留产品头，SHA256 `f769f0c83b39838747ab8a640c1640fa480331f72135acd902f8484881f5f76e`。分折累加 FP64 正规方程，拟合峰值 RSS 约 1.36 GiB。导出锁包时训练缓存逐项重放，八个折头完全一致，`export.json` 记录两种训练范围及导出脚本摘要。
- `replay.json` 汇集登记、缓存与坐标预测摘要。`metrics.csv` 包含每折、每产品、开发组、三状态、内部区域、错位控制和完整区间。`summary.json` 的 SHA256 为 `a6afbbcf1bfd76071a841204dfc567c8aee46cadd13be501f8c1bd1b83254e83`。`show.py` 和 `show.log` 为分层表核对。
- 六项 CPU 测试通过。额外将留出折输入置 NaN，对比独立最小二乘，验证求解不使用留出折。检查十套导出权重的均值与截距。两组各取首尾工件，用锁包权重、另一种池化索引和直接归一化逐点重放，三种输入在 whole/tile 下与原预测误差均在 1e−11 以内。未跑 GPU 或改变宿主。

从实验根目录重放到新目录。锁定相同环境与 CPU 线程，头文件哈希漂移时重放将停止。以下命令均已运行。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ori="$LT_ROOT/scores/coordinate-probe-f8f9ee3b-045b-4292-8fa3-01811ec38cd2"
export TMPDIR="$LT_ROOT/scores/coordinate-probe-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
export HF_HOME="$TMPDIR/hf"
cp "$ori/plan.md" "$TMPDIR/"
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.coordinate_probe "$TMPDIR" > "$TMPDIR/train.log" 2>&1
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.coordinate_probe_replay "$TMPDIR" > "$TMPDIR/replay.log" 2>&1
timeout 180 taskset -c 8-11 "$LT_PY" -B -m lt.coordinate_probe_score "$TMPDIR" > "$TMPDIR/score.log" 2>&1
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.coordinate_probe_heads "$TMPDIR" > "$TMPDIR/export.log" 2>&1
cmp "$ori/coordinate_heads.npz" "$TMPDIR/coordinate_heads.npz"
PROBE_LOCAL=1 timeout 180 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_coordinate_probe.py -v > "$TMPDIR/test.log" 2>&1
```

`PROBE_LOCAL=1` 的集成测试固定读取原始锁包与预测，`cmp` 另核对新导出的包。

完整 CPU 重放在 `$LT_ROOT/scores/coordinate-probe-15fc210d-cd69-4f51-826c-6d45ea837b94` 通过。`heads.npz`、`coords.npz`、`metrics.csv`、`coordinate_heads.npz` 均与原件逐字节一致，见 `artifacts.sha256`。两次运行的 RSS 字段依现场内存而变，摘要文件本身不要求逐字节一致。
