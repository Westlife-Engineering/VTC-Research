# DINO21 · 每品正常负荷与二元早停

[研究分树](../results/loadbound/TREE.md) · [结果](../results/loadbound/REPORT.md) · [登记](../results/loadbound/runs.md)

这是开发复盘。所有脚本从实验根目录经 `./run` 执行，顺序与完整参数见各 Run 的 command。首个 GPU 初始化失败的 Run 留档。每份归档有当时的代码副本。复核输出、代码快照和导出轻量表用 `python3 -B -m loadbound.export`。纯数组单元测试用 `python3 -B -m unittest loadbound.test_cpu`。

1. [design.py](design.py) 输入每品首读原分和一个或两个后读原分，均为 16 件正常件。每层独立按同品 16 件总体标准差标准化，两个后层取标准分均值。首分为 x，后分为 y，有界全算分为 z = min(x+u, max(x−d, (x+y)/2))，开发门槛 t = max(z_trainfit)，严格大于报警。x−d ≤ t < x+u 时读取后分。在其余情况下，区间整体高于 t 或整体不高于 t，所以首读判决与全算相同。未读取后分时无法保证给出完整 z 或相同峰位。
2. 每个 r = 0, 1/8, …, 12/8 有自己的 t。sym 使用 d=u=r，veto 使用 d=1.5，u=r。每个候选另做 16 次留一，逐次重估对应 15 件各层均值、标准差和有界最大值，只记录被留出件是否复查。同一候选的原始批和留一复查数均不超过预算才可用。取最大可用 r，veto 若全不可用退回首读。sym5 的 5 是总件数，sym_10 的 10 是半径的八分数即 1.25。留一各折重叠，选档与估计复查率用同批样本，不能推断设定后真实触发率的上限。
3. [observed.py](observed.py) 只从 [DINO14b](../results/runs/20261226T232059Z-gpu39-ae204fb12dad436da1ac571418841b3d.json) 恢复 trainfit 与开发图分，用 [DINO12b 质量核查](../results/runs/20261226T232237Z-gpu39-091b6da4cc6e47a0babebd1197e8137b.json) 的结果复核既有各臂。逐品 JSON 记录 16 个 trainfit 再接开发，保存 t、下限 d、上限 u、完整分、调用与报警位置。保留单读、无界均分、固定修正半径和同界全算。打乱在品内保持开发升级总数，按精确入选概率求期望。额外独立置换训练件的调用并重估门槛，使用 [U23](../decision/counterfactual.py) 的最大值分布。每次被强制提前停止仅用 x，选中才用 z。训练和开发两次置换均有原臂动作直方图，不提供可部署控制量。
4. [repeat.py](repeat.py) 复用 [DINO14c](../results/runs/20261226T232238Z-gpu39-cc05af3b1a644bec8ae9c860b5ee165d.json) 已归档的 P1 正常件互补分组，逐次复算并回归原格、分散峰的固定 1.5 和首读字段。每个产品两组 A/B 各 16 正常，AA 用 A 选标准化、半径和最大值。AB 仅最大值换成 B。BA/BB 对称。每品 NPZ 的 draws 轴为方法、分组、指标、重分，下标表见各 Run 的 summary.json。P1 的 rate 为最差品正常开发升级率，opposite 为与拟合相反一半中的最高升级数。仅 AA 与 BB 时另一半没有参与确定最大值。
5. [live.py](live.py) 复用 [DINO12b](../smalltower/views.py) 单图程序、参考库与缩图。重新获取本批拟合分及规则，离线结果只用于核对和置换对照。预定置换沿用 DINO12b，单次随机实现与精确期望分列。[check.py](check.py) 复核所有返回分与坐标、报警，重算配对时间。原 19 臂与另批 4 臂均用相同 GPU UUID。附加臂通过 `--bridge` 启用。FIFO 用 [DINO19](../flow/simulate.py) 抽样与递推，时长全部取对应本批实测，跨臂共用工件与遍次。
6. [eligibility.py](eligibility.py) 的排名资格作用于**原始首读分**。仅严格高于 16 件训练正常第 k 大的查询，才允许修正 ±1.5。其余位置修正为 0。这是一条预先固定的分数函数，换报警门槛也不会扩大资格集。单独检查有限训练池的精确边际，禁止用开发正常件设置排名门槛。每品 NPZ 的 grant/open 为与选档相反一半的允许数/升级数，fraction 和 rate 为开发正常件对应比例。P1 上这四项均取逐次最差品。over5 与 over_open 为开发正常件和互补训练正常件复查超过 5/16 的指示量，P1 取任一品超限。
