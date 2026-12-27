# DINO28d · 逐参考剔除

[研究问题](../results/witnesses/TREE.md) · [报告](../results/witnesses/REPORT.md) · [登记与原始命令](../results/witnesses/RUNS.md)

从实验目录逐尺度运行，示例沿用原父。复算时另设唯一 tag，按父顺序把下游命令改到新的登记。重试需另附失败父。

```bash
./run --cpu --kind analysis --tag DINO28d-280-replay \
  --parent 20261227T005101Z-gpu39-bc7f27c6f5cc4a82b780a7dc369ecdf9 \
  --parent 20261227T010113Z-gpu39-48b2b6eba2ba4f0aadb163d0000bcd51 \
  --manifest trainfit --split extra/trainfit/dev/visibility \
  --model facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  -- witnesses/evaluate.py
```

1. [evaluate](evaluate.py) 校验 [DINO28a](../reliability/retrieve.py) 距离哈希、工件和参考顺序。用 [subsets](subsets.py) 深度优先递推逐格最小值。每品输出 <产品>.npz，首轴 0–254 对应非空掩码减一，位 j 表示原顺序下标 j 被保留。255 对应逐格第二近，256 对应整图八次删一后取最大原图分。raw、score 分别为两峰均值和本行 trainfit 标准分，ix 为两峰光栅编号，center 为 median 偏移后的 15 倍细网格编号，drop 为整图分最大时删掉的参考。每条记录与 <产品>.json 的 ids 对齐。按 [DINO28b](../reliability/adjust.py) 核全库、第二近原有图分、两峰与中心及无面积指标。
2. [summary](summary.py) 前四个父为四个尺度结果，读各自 by.csv，按参考数量汇总每品及独立抽样下六品均值和标准差。单位是随机参考集合，不对重复工件作独立估计。
3. [path](path.py) 以 summary 为第一父，按 [transitions](transitions.py) 做同一正常集合下的加入与交换，另存各品各尺度每个正常件的净变化份额和剔除后差值 normals.csv。各份额由对同一事件内比较翻转的正常件等分得到，按事件再平均。
4. [trace](trace.py) 以 path 为第一父，从 DINO28a 缓存核每品所有 trainfit 和开发正常的占优参考与局部补位，按同一行号跨尺度做敏感性诊断。只恢复选中位置后仍重选峰。drop_design 对瓶盖和 USB 固定为 4 和 7，余品取该图最坏删一参考。
5. 单元测试用 `python -m unittest discover -s tests -p 'test_witness*.py'`。含全子集闭式对照、并列、交换双向性和显式穷举正常子集分摊。

## 原八件内部的格位删除

- [local_retrieve](local_retrieve.py) 用原 280 推理和矩阵乘法。每个查询格选取获胜参考，按该参考内积降序稳定排序取前 10 格。全体八件的最近距离、位置须与 DINO28a 完全相同。另存 390 次在相似度全矩阵上真正排除列后的逐格最近距离。
- [sparse](sparse.py) 和 [local_apply](local_apply.py) 对全部 (8×400) 个删除中心分别检验 1 格和同件内 3×3 区域。排除最多 9 格，所以保留前 10 格足够。获胜参考以外其余七件未变。新距离取同件内首个存活值与另外七件最近的较小者。因删除只能提高逐格距离，g2 只需将原先两个胜出格与所有提升格重新竞争，再取来自不同 2×2 单元的前两名。距离并列依次按单元及格位光栅序。验证全矩阵另算的 390 张距离图和由它们得到的两峰位置及图分。
- apply 输出每品 npz，轴依次为半径 0/1、删位 0…3199、工件序号。删位为参考下标×400+行×20+列。raw 为新图分，peaks 末轴为峰序。raised 为距离严格上升的格数，same 严格由同参考补位，switched 严格由另一参考补位，blocked 为原两峰中受影响的格数。未调用开发掩膜。
- [local_score](local_score.py) 由已存 raw 重新计算各删除臂排序、同品 16 个 trainfit 的最大值报警和配对指标。标准差为正，逐品标准化前后的严格比较等价。输出每品每半径 3200 个删除臂的 npz 汇总与各种选位概率。按 15 件最大变化选位时，各件先取抬升最大的删除位置，再按抬升降序、格位编号升序、工件行号升序排，以 C(n−1−j,14)/C(n,15) 作为排名 j 从零起的选择概率。测试含模拟并列下的显式枚举。开发正常和微小异常选位、m14 最好最坏仅作事后对照。

## 正常重分与扩展支持

- [repeat](repeat.py) 和 [repeat_score](repeat_score.py) 在原 16 个 trainfit 上枚举 12870 个 8/8 划分。每折输出等概率选位的期望，所有并列位置均分。与 d2 三组各取 15 的诊断不同。
- [expanded](expanded.py) 将追加库逐格距离作为原 8 件删除前后共同的上界，核所有原位删前后图分，再独立对 1880 个焦点与选择案例查稠密重排。对给定的旧位置，contrast.csv 的 added 列取 0 表示原库，8–63 表示单独加入对应参考，64 表示全部加入。fixed=1 表示预设关键格，其他项取完整 16 的最大抬升规则中并列最靠前的位置。组合分布见 paired.csv。宏平均另按所有并列位置取均值。
- [bound](bound.py) 对原 8 和 64 件两种库的每张图，直接从完整张量算逐格最近与第二近，更新每个删一案例并重新选择双峰。与早先原 8 件的原分逐值复核。原 8 和新增 56 的所有下标沿用 [DINO29b](../reservoir/distances.py) 顺序。64 件结果的范围表分别列整个库、删旧件、删新件。完整逐参考明细在 bounds 登记的 reference.csv。
- [absorb](absorb.py) 先按产品和尺度存原两张图、图分、两峰和新增最近来源，再对开发微小标签做重叠与匹配诊断。四尺度只用原协议读出。按每图掩膜像素中心分配到格，不做裁剪加粗。比较格内原始距离时，未相交候选按距离最近选、同差按光栅序，可重复使用，仅保留差不超过 .005 的目标。每图各格按其占该掩膜面积加权，再按品内匹配面积权重归一，最后宏平均。其他掩膜作为空间对照时，每张目标图留出自身，用同品所有其他微小件归一掩膜的均值。
- 后三项仅使用 29a 登记的追加参考，执行参数为 `--manifest-path "$IED_ROOT/runs/20261227T011707Z-gpu39-1fbca6f4baef4dbd83831afe3bc5f750/pool.jsonl" --split extra/reservoir/trainfit/dev/visibility`。各次登记存绝对路径。扩库未重抽特征。
