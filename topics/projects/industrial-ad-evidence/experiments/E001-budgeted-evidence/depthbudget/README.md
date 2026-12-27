# DINO36 的代码

[实验分树](../results/depthbudget/TREE.md) · [研究报告](../results/depthbudget/REPORT.md) · [Run 复核索引](../results/depthbudget/runs.md)

用 E001 根目录 `./run` 以 `--manifest trainfit --split extra/trainfit/dev` 执行。各节点完整参数和有序父本在索引的回执 `command`。脚本数据按工件键连接，模型、图像、逐件输出与源快照都在仓外。所有部署候选均使用单工件、六品开发集和每品训练分区。DINO3a / 26b 的存档行若含另组开发件，只检查上游行号或校验和，分数和结果只取本支 16 训练正常和开发件。

|节点|入口|输入与用途|
|---|---|---|
|D36a|[dense.py](dense.py)|DINO3a 稠密距离和第12块先验。逐产品提取各层峰、训练阈值、影子门槛和动作。|
|D36b|[positions.py](positions.py)|仅在峰位取 3 块特征，复用冻结 VH，核对原末层坐标。|
|D36c|[quality.py](quality.py) 与 [design.py](design.py)|计算原图有序等面积送审。重抽阈值，交换报告层，256 次置换。|
|D36d|[serve.py](serve.py) 与 [audit.py](audit.py)|同图 CUDA graph 保存首段状态并按需执行后段。单卡两批，逐件独立重建像素和计算量。|
|D36e|[exchange.py](exchange.py)|交换判分与报告层，按同一批正常件最大秩的二维精确分布核增减，置换算边际期望。|
|D36f|[cache.py](cache.py) 与 [compare.py](compare.py)|同图全塔保留一个早层状态，末层报警后才做早层查库。与跨尺度策略在同卡执行。|
|D36g|[cross.py](cross.py)|固定图级报警，离线交叉选峰层、18 行局部层、形状。|
|D36h|[reuse.py](reuse.py) 与 [rerank.py](rerank.py)|局部查库重排及完整复核。只重排首轮或后续最终一轮已查的候选。|

[export.py](export.py) 只校验归档和摘录表列。在 E001 根用开发环境 `python -B -m depthbudget.export` 执行，无模型推理。锁、正式运行时限和分区规则遵循 [PLAN](../PLAN.md)。

D36i [bridge.py](bridge.py) 专门检查 280→784 时两个层次的门槛、分数和位置交叉。[early.py](early.py) 是 D36j 的服务，[early_audit.py](early_audit.py) 是与 D39a 逐工件连接的复核。可在引擎拟合后调用 `engine.call(img,"mixed",hook=fn)`。仅已确定报警时调用 `fn(low, orig, first, far, t, engine)`。参数依次为 400 个栅格标准距离、两个 CUDA 原点索引、相同索引的 Python 列表、是否相距超过 100 原像素、门槛和当前服务。`engine.third` 只在钩子内表示本次首图的第三块输出。返回 Python 布尔值，真则直接补 784 到第 11 块，假则使用本图换点。钩子费用由请求承担。已实测的策略写在 `call` 的同一个分支上，外部钩子只提供接口。
