# DINO49 · 正常图能否给产品定档

[方案、变动和失败](../results/prodmapping/TREE.md) · [结论和口径](../results/prodmapping/REPORT.md) · [12 个 Run 的命令和父本](../results/prodmapping/runs.md)

仅使用六品已开放训练正常、既有开发记录和原有冻结模型。按 E001 [PLAN](../PLAN.md) 先登记，用实验目录中的 `./run` 复现。环境、锁、GPU、模型版本、父本、完整命令见每条记录。复算需将后续父本改为新 Run ID。所有数字以对应的脚本快照和运行目录原始文件为准。

1. [probes](probes.py) 和 [extract](extract.py) 每次处理两品，保存训练正常原图、人工改变和各档真实视觉响应。D49a 三个 GPU Run 只产生离线选档依据。全距离与掩码覆盖后处理耗时不能用作在线延迟。
2. [price](price.py) 只导出 D37h 单档的两项跨品价量。[summary](summary.py) 按确定性散列槽移除产品及图像标识。[decide](decide.py) 只消费这两份投影，锁定 33 个映射。该次序约束信息流，不能替代新产品验证。
3. [review](review.py) 核验选择、训练原分和开发工件顺序，回放 D37h 的两次耗时和一次质量，在 D37i 的限制内枚举十档组合。各品权重与尾限制沿用 [menu](../reexpand/menu.py)。
4. [shift](shift.py) 每品在储备正常中拆出 16 张做选择，另 40 张只用于抽设报警门，256 轮。第一轮之前另核共用 56 张时的结果。门槛改变后不复用时延。
5. [references](references.py) 在既有 D43b/c 八库上重选 CV 档，接 D50a 交叉核对。换库借用保持当前服务不变，双方使用同样的另外 48 个设门正常。`other` 仅指去掉首个支持库，开发工件和 T16 仍复用。
6. [export](export.py) 在实验目录以 `python3 -B -m prodmapping.export` 核对 [索引](../results/prodmapping/index.txt) 内每个 Run 的产物清单、摘要与源快照，导出保留 6 位小数的简表。仓外目录包含完整组合、分层和逐次记录。
