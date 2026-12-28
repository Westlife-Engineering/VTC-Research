# A6d · 共同偏移与同图差异各起什么作用

2026-12-28 · gpu41 · Tier 3。以下为执行前约定（workspace-inference）。[A6b](FIT-MOVEMENT.md) 发现 A1 第 96 步的共享能量占比较高。用同一网络的输出更新做干预，检查全局共享偏移本身和移除它以后的读出。能量高不预设读出收益高。四个 A1 模型、数据修订及命令见[训练验收](FIT-TRAINING.md)。

## 模板锁

仅用 A1 的 warm 前 192 件、原有路由和首张训练参考，各 64 件 Global、DIV、Pool。保持 448²、16 个参考视觉token、64 个待检视觉token。先复核训练登记、载入检查点并重建缓存，对照原训练 384 个张量指纹。模型冻结，在 CPU 按工件计算，每件只用一次。U 是上投影层的 FP32 输出，直接从前向读取，在加回输入和 BF16 舍入之前取值。逐件对 64 个视觉token 求均值，再对 192 件取等权平均。FP64 累加，结果转 FP32。

每个架构只有一条 3,584 维向量 S，跨部署路由、预算、产品和工件复用。拟合阶段不读取开发件。明确区分这里使用的投影值 U、A6b 的 FP32 加回后差值及 BF16 实际差值。后两者含不同程度的数值舍入。

## 八格及验收

对于一张开发图，以该网络的实际更新 U 和本图待检视觉token 的更新均值 M 定义三项。S 为训练固定的共同偏移，O=M−S 是整张图相对模板的偏移，P=U−M 是图内各视觉token 的差异。S 和 O 对所有待检视觉token 共享。开发集不再重新估计 S，故开发集上的 S 与 O 未必正交。

| 组合 | 写入的更新 | 解释 |
|---|---|---|
| none | 0 | 关闭 Adapter |
| shared | S | 只保留共同偏移 |
| object | M−S | 只保留待检图特有的均值偏移 |
| spatial | U−M | 只保留同图视觉token 间差异 |
| mean | M | 保留两项均值 |
| center | U−S | 去掉共同偏移 |
| shared_spatial | S+(U−M) | 去掉图像特有的均值偏移 |
| native | U | 完整更新 |

- 比较 Wide 与 DIV 分列，每路 16、64 个待检视觉token 分列，参考固定 16 个视觉token。dev1/dev2 原序、每件四题 B4、四个 A1 第 96 步网络。相同预算、路由和工件时，未写回特征、坐标、来源、正常参考、题面和首词位置应一致。FP32 下先合成，再加原始输入，最后只舍入一次至 BF16。关闭与完整两臂对照 VS1 或 VS3，核对首词与候选分数。
- 建议报告 shared−none 与 native−center，分别问共同偏移单独有效吗、给定其它分量后还有作用吗。三个主效应各在余下四种背景下平均开减关的差值。二因素交互为两次开关差之差，再对第三因素取均值，三因素交互为两项二因素差之差。按同件配对，任务和预算分开。部署样本参与了早期探索，此项限作机制诊断。
- CPU 原始更新重放与 GPU 前向可能有微小数值差异。逐位验证写回时以实际 GPU 保存的 FP32 更新为依据，单独对照 CPU 的更新差异。观察输入和计算路径只证明干预按设计发生，质量须另读开发结果。

## CPU 模板生成

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
taskset -c 12-15 timeout 1400 "$LT_PY" -B -m lt.fit_offset --templates --out "$LT_ROOT/scores/a6-fit-offset"
```

生成前状态为 unverified。

## 验收明细与数值边界

2026-12-28 06:25 UTC · GPU 干预前锁定。对每个 `A6d-{k}-{base}-{arch}` 的 384 件、每件 8 格，按原登记 VS1/VS3 的同件布局核对所有原特征、来源和四题位置指纹。按运行源码、文件与登记复核配置、单参考、模板、权重、处理顺序及完整性。从开发缓存重建原输入，仅核查部署输入，不用来构造模板。每件核验所有格的 U、M、S 摘要相同，关闭、仅共享和完整更新检查增量或输出摘要。模板生成和开发验收在独立进程中进行。

用每个作业保存的前四件 GPU 实际 z、U、M 逐格复算 FP32 增量和 BF16 写回，要求哈希完全一致。CPU 独立计算网络投影及 U 对本图待检视觉token 取的均值，以相对 L2 误差 ≤1e-4 复核 GPU 的 U、M，保留最大绝对误差。投影前后舍入另行区分。全量原输入一致不等于逐件八格输出全部独立重算，预测和读出评分另行验收。


**术语校订**。2026-12-28 06:28 UTC，统一用视觉token 描述模型输入，计数、公式、阈值与比较方案不变。校订前预注册保存在 gpu41 的 `$LT_ROOT/scores/a6-fit-wording-lock/FIT-OFFSET-prereg.md`，SHA-256 为 `c1dca68d8fb53093c11486911ce9f9464fe3891e2d7a22c9ec93a3c6e515acc1`。同目录的 `FIT-OFFSET.md` 保留校订前全文。

## 模板与部署输入预验

2026-12-28 06:25–06:29 UTC · local-measurement。已按上节命令生成模板。目录为 gpu41 的 `$LT_ROOT/scores/a6-fit-offset/`。每份 .pt 只含单个 CPU FP32 向量，按 `torch.load(path, map_location="cpu", weights_only=True)` 读取。生成时程序快照为该目录的 generation.py，SHA-256 `af3c1d1f45975bce3b726bda0839b617b5a91e62ea62112ad5eed211bd5d6298`。当前 [fit_offset.py](../lt/fit_offset.py) 另含独立验收入口。模板摘要 summary.json 的 SHA-256 为 `9056a8e084aa326c199afcc4844dac83755cd5cb65cead36efdb6364775a3542`。其中 templates 按网络保存文件摘要、张量摘要、建模检查点和来源运行。训练证据见[训练验收](FIT-TRAINING.md#已登记训练的预验)。

| 文件 | S 的 L2 范数 | 张量 SHA-256 |
|---|---:|---|
| m128.pt | 7.8320 | `1a8558afd3d1e53c6e0c042bd9aa44cbd2974a360559c021ac70d25ac793eca6` |
| m512.pt | 12.2545 | `b045941d2c36334b5c3512e840054f0e2fbe1fd672a5fba3d1b4ff9965b04222` |
| m1536.pt | 14.5811 | `53cdf39ab2a882e89ca37ddeef429c44f1db2c6fe8b0b890f294e879e728e1d6` |
| t320.pt | 24.6792 | `0b65e36d54b622e04e114efc544307531d60ff9d3fb65fc66476929811471c4a` |

[16 个待检视觉token](../configs/a6d-16.json) 和 [64 个待检视觉token](../configs/a6d-64.json) 共 16 个作业的网络、路由、模板、父运行和预算已按配置对账。独立复算的四份训练模板与落盘值逐位一致。原 [VS1](../configs/vs1.json)、[VS3](../configs/vs3.json) 共 10 个对照作业覆盖 384 件 × 2 路由 × 2 预算。共 1,536 组待检视觉token 对应的索引、来源、原始特征、参考和位置均匹配。按开发缓存重新取值，所有特征摘要匹配。对照布局摘要为 `1494804fdcb57049ff9cfc5995f28356113d76c76b2089deddb73726bf31f4d2`。

沿用模板生成的 CPU 环境。以下前两条已通过，[4 项合成测试](../tests/test_fit_offset.py) 覆盖舍入前均值、八格算术、写回摘要及位置漂移拒绝。预验目录 summary.json 的 SHA-256 为 `f145f6b9ff5ce0f3bf58394b07c0e2a9953b89c146a70e4c6753dd21f9460a38`。预验没有读取新 GPU 作业的干预结果，第三条全验命令待 16 个作业完成登记，当前 unverified。

```bash
taskset -c 12-15 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_fit_offset.py
taskset -c 12-15 timeout 1400 "$LT_PY" -B -m lt.fit_offset --preflight --out "$LT_ROOT/scores/a6-fit-offset-preflight"
taskset -c 12-15 timeout 1400 "$LT_PY" -B -m lt.fit_offset --out "$LT_ROOT/scores/a6-fit-offset-audit"
```
