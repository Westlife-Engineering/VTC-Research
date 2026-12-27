# DINO26b4 · 低分辨率两处复核中心的归因

[假设](../results/centroidstudy/TREE.md) · [报告](../results/centroidstudy/REPORT.md) · [运行与逐条命令](../results/centroidstudy/RUNS.md)

本目录全为 CPU 分析，仅读取六个开发产品的既有 DINOv2-S/14 结果和评分所需的开发微小异常标注。入口在实验根目录运行，沿用 [b3](../results/runs/20261227T005724Z-gpu39-e0cfffc5fbfd490381a3db2d794fdc4e.json) 对应的原始数组及正常统计。下游父记录的顺序有意义。查运行页每条 JSON 的 command 和 parent_run_ids 可复核，重新生成时应传新得到的上游 ID，采用新标签。重试须额外附失败父。

```bash
./run --cpu --kind analysis --tag DINO26b4-fit-replay \
  --parent 20261227T005724Z-gpu39-e0cfffc5fbfd490381a3db2d794fdc4e \
  --manifest trainfit --split extra/fit/trainfit/dev/visibility \
  --model facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  -- centroidstudy/base.py
```

| 步骤 | 实现与输出 |
| --- | --- |
| 三组特征 | [base](base.py) 核数据摘要、几何模板、工件 ID、真实偏移和 b3 参数，输出按产品的 features、models、pred |
| 真实等面积 | [real](real.py) 复用 [主评分](../subpatch/learn.py)，逐像素数核原始面积表和总体指标，再算六种加入顺序的平均边际 |
| 零对照和重拟合 | [controls](controls.py) 预存各训练扰动的参数和预测，[nullscore](nullscore.py) 核主读后评分 |
| 轻量替代 | [cheap](cheap.py) 预存只用邻域及 RGB 的预测，另含等方系数和固定均值，[cheap_score](cheap_score.py) 比较真实工件 |
| 配对区间 | [uncertainty](uncertainty.py) 从两个评分读面积表，按产品重抽和逐个删样本 |
| 严格合成外推 | [sim](sim.py) 传产品下标 0 1、2 3、4 5，分别存对侧底图训练参数、量化预测和两档面积。[strata](strata.py) 以三个分片为前三个父，核对 changed 及分层 |

## 工件与接口

同品 8 参考建库，16 个 trainfit 提供正常统计。另用六品各 16 个历史 fit 正常工件作合成底图。目标产品所有编辑从模型拟合排除，共 96 个底图与 774 条真实记录 ID 互斥。真实行沿用各品 trainfit、开发、G02 顺序。G02 是同品同类另一件 C1 无标注的异常工件，仅随父数组保留，未当正常或加入定位分母。真实掩膜直到预测固定后的评分才使用。更细数据规范见 [生成](../subpatch/generate.py) 和 [抽取](../subpatch/collect.py)。

读取 [首个拟合](../results/runs/20261227T005958Z-gpu39-752ea5fbddb740cf88e5d6113e460ef1.json) 的 artifact_uri。每品 <产品>.models.npz 的 VH、HR、VHR 等加 .weight 和 .bias 是已合并标准化的原始尺度参数，维度 d×2 与 2，输入每峰一行，经 x @ weight + bias 输出 y、x 偏移。<产品>.pred.npz 含 sites 和各模型 .value、.ix。使用 [特征与量化](../subpatch/features.py) 的输入顺序和类型。V 是峰位第 3 块单位向量，按父缓存转 FP16 后转双精度。第 12 块热图取 3×3，边界按最近坐标复制。热图先用本品正常首分统计标准化，记九格减中心为 D，D 除九格标准差为 T。M 是正的超中位部分加权重心，W 用 exp(v−max v) 加权，两者均按邻格行列位移计。G 是首图当前 14×14 块内按 RGB 梯度强度加权的重心，A 按到各通道中位数的平均绝对偏差加权。拼接 H=T,D,M,W，R=G,A。廉价分支直接用字母顺序，TDMWGA 对 HR 完全复核。坐标量化到每格 15×15 的格心，截断两轴到半格，四舍到最近偶数后限 ±7。两处共用 [原图像素总额](../mapfusion/area.py)，各像素按到较近中心的平方距离排序，再用光栅序打破并列，去重且裁边。
