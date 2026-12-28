# E001 · 同件换视角的可见性监督

2026-12-28 · Tier 3 · [清单与隔离](DATA.md) · [训练目标](../TRAINING.md) · [实现](../lt/multiview.py) · [CPU 测试](../tests/test_multiview.py)

## 先问每张图，再问换图后能否改对

下表是已锁[清单](DATA.md#双视角只问可见性)的 local-measurement。每件只取指定两张图，逐张独立前向，各自只用同机位的正常参考。相机变化与可见性变化在同一产品的同一机位组合内配平。每 8 件有两件左图可见、两件右图可见、四件双正常。不可见只指异常工件当前视角有明确阴性证据，另一机位能看见缺陷。

| 清单 | 完整组 | 工件 | 可见性变化 | 双正常 | 视角 |
|---|---:|---:|---:|---:|---:|
| pair_train | 96 | 768 | 384 | 384 | 1,536 |
| pair_dev | 18 | 144 | 72 | 72 | 288 |

清单只出可见性题。两侧按照选项语义重排成 Yes、No。每次更新分别统计三个损失的有效工件数。

1. Task 对每件两道单问交叉熵取平均，再对全部工件平均。
2. Change 对一张可见、一张不可见的工件，要求可见图的 Yes−No 分差比不可见图至少高 `gamma`，不足的差值为损失。只对这些工件平均，已满足间隔的有效件以零损失计入。
3. Stable 对同件双正常视角的语义概率计算 Jensen–Shannon 散度。用两侧对数概率计算混合分布，两侧均有梯度。只对双正常件平均。不会把不可见视角或异件同类图作为 Stable 样本。

单次更新先固定工件及各项分母，再逐件独立计算两侧前向，对当前工件在整批目标里的份额反传。梯度累积完成后更新一次 Adapter。首版每件只保留两个前向图，没有分次重算，显存和实际 7B 更新轨迹须在目标设备验证。只向读图路径提交照片与所属题面，不把另一视角、配对标签或掩码提供给路由。各槽实际视觉token 及路由来源见对应 Run 的 `inputs.jsonl.gz`。

## 训练和消融

`grouped_pairs(rows)` 校验完整清单、同件及机位关系、题目、角色与支持，保留原顺序。`flat_views(rows, reverse=False)` 按工件先左后右展开，供准备缓存和开发评估使用。只有开发组可用 `reverse=True` 交换选项。训练用 `train_pairs(host, rows, c, out, start)`，复用 [learn](../lt/learn.py) 的实际路由、初始化和保存，以及 [worker](../lt/worker.py) 的优化器与断点恢复。每次只用一个固定路由和待检预算。配对配置固定 `fields=["vis"]`、`stride=1`，按工件切分。训练范围和 `objects_per_step` 要覆盖完整 8 件组。默认试每次 8 件、1 轮、`gamma=1`。

| pair_mode | 生效目标或读数 |
|---|---|
| probe | 仅用训练清单前 `probe_steps` 个完整批次，默认 3 批。记录 Adapter 的 `up.weight` 分项梯度大小和相对 Task 的余弦。无参数更新，保存第 0 步初值 |
| task | 同工件、同视角、同题量、同更新步数的单问控制 |
| change | Task 加真实同件 Change |
| stable | Task 加同件双正常 Stable |
| both | Task 同时加两项 |
| permuted | Task 加异件 Change。只对 Change 组置换右图，同产品、同有向机位、同选项与同答案关系，右图各用一次。双正常仍做原逐图 Task，不加 Stable |

`probe_terms` 为各臂考察的辅助项并集，默认 `["change","stable"]`。取每批各项梯度累加后的范数，跳过零值再取中位数。按 [TRAINING.md 的比例](../TRAINING.md#四个权重怎么定)生成共享 `pair_weights`，默认 `beta=0.3`。缺少有效批次的辅助项不会获得权重，应先补测。各训练臂复用该字典，未启用项归零，保留其余项原权重。调用方需绑定探测父 Run、训练起点与完整配置，不用开发结果估该比例。

默认 `pair_schedule="fixed"`。选 `"linear"` 时按本段全部更新从零线性增到两倍，单步用固定值。断点续跑保持优化步位置。`stream.json` 将训练内核、清单、初值、学习率、选项和损失配置绑定到权重状态。`exposure.json` 用于核对各臂源工件和视角候选序列，异件对照的实际配对要另查逐输入记录。相同样本哈希不能单独证明实际读入路径相同。

## 开发读数

`pair_metrics(rows, predictions, reverse_predictions=None)` 只接收完整组的 pair_dev。两份预测各为同一臂的 `question_id → 预测记录`，以新题 ID 核验反序预测。支持每机位第一张参考或前两张参考。检查点、视觉token 预算与运行设置由调用方另按 Run 身份核对。逐视角指标按实际请求计数，两序时每视角有两次请求。分别报告真实首 token 与选项约束下的可见和微小召回、正常和不可见误报及非法回答数。非法回答在联合正确率计错，误报只数明确 Yes。

`change_success` 对可见性变化工件、`stable_success` 对双正常工件，分别要求同件左右都正确。输入两序时必须四次都正确。报告时区分两序读数和单序读数，并同时看两种关系。全答 No 的逐图准确率可达 75%，其变化组联合正确率为零。当前验证采用直接问答，不从开发集拟合门限。

## 自查证据

2026-12-28 gpu41，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。CPU 8–13，CUDA 未初始化，GPU·h 为 0。实验目录中已验证如下测试。

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 300 taskset -c 8-13 "$LT_PY" -m unittest discover -s tests -p 'test_multiview.py' -v
```

四项 CPU 测试通过（local-measurement）。使用真实清单和模拟图像特征、26 个参数的小网络。核对换序和换侧的损失、两侧梯度、逐件累积与整批梯度一致、跨角色与错位拒绝、五种训练模式的样本数及更新数、模拟探测无更新、断点恢复。连续两步和第一步后恢复的最终参数 SHA-256 均为 `16f8f3f32edfc8b8886b985e0a140072a1ede1ebf29c9318e57a503a0808bf1c`。CUDA 随机状态存取用模拟对象替代。上述测试不验证实际 7B 显存、任务效果、GPU 梯度确定性或生产断点恢复。

回填 Run ID `20261227T214006Z-gpu41-e005079ebc25469fa8811817af27abb0`，原始命令、日志和源码快照在 `~/vtc-runs/lightweight-training/E001-routing-adaptation/manifests/multiview/`。其中 `test-v1.log` 的 SHA-256 为 `5cf9aa901f130867edf5deb4c76d9b7c33f756a10eb175347ffbd3ef3b29e6d9`，`receipt.json` 为 `da6b66457c2492b1aa1f900088dc349bad58782ff02606ebb8227978829a8573`。
