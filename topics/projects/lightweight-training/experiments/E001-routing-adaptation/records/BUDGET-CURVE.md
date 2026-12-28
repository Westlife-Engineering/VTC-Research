# B3 · 同一 Adapter 的逐图预算曲线

[协议](../ROUTING.md#b3-弹性分配) · [探索树](../TREE.md) · [样本](DATA.md) · [三档读数](../configs/b3-h1.json) · [CPU 评分与策略](../lt/budget_curve.py) · [测试](../tests/test_budget_curve.py)

## 可反证的假设与边界

`workspace-inference`。图中高偏离区域越分散、疑点所在粗格的合并误差越高，读更多视觉token 的预期收益可能越大。检验同一冻结 Adapter 下，按训练集估计的收益分配能否超过固定 64 和跨图置换。先看同总量、逐图知道答题结果的上界。若上界小，扩展预算跨度或更换表示后再评。若上界大但换图无损，保留固定档并检查收益能否跨工件预测。

两套独立曲线分别对应 A1 的 `m512` 和 E1 的 `e1_map`。每套的权重、宿主、特征、题序、支持和选择器固定，448²、单参考、同机位、块 16、wide，三单问同批处理。每个请求送入 LLM 的参考视觉token 固定 16，待检视觉token 取 16、64 或 112，额外数量为零。每图三问共用同一次选档，另设纯题型对照。三档反事实在 GPU 上全部实际作答，CPU 回放对应答案。三档评分的工作量、在线一次选择和端到端时间分别核算。本记录只对齐视觉token 数。

## 训练与无标签决策

1. 从 **route 的 768 个训练工件**收集三档可见性、类型、定位的候选字母 logits，先减最大值再以 FP64 算候选交叉熵。三个题型等权平均得到每图损失 $L(k)$。两个回归目标为 $L(16)-L(64)$ 与 $L(16)-L(112)$。报告首符号严格准确率和候选约束读数，不把候选损失解释成实际作答。
2. `image_features(routes)` 复用单张支持下的 wide 偏离图和待检图全量 merger 输出。16 个输入为偏离的五个分位数、最大值、最高两格均值、MAD、三段排名 1–16、17–64、65–112 的两项相邻均值差、空间方差、归一化熵，以及 2×2、4×4 粗格合并后的普通与加权均方误差。空间与误差权重取高于中位数的正偏离，退化时均匀。误差除以全图视觉token 平均平方范数。单参考无参考间分歧。名称、产品、相机、题干、掩码、候选答案和模型置信度均不作为输入。
3. 仅以训练工件估计均值与标准差，标准差小于 1e−9 时置分母为 1。线性回归的目标为按件平均的两项误差平方和加 0.1 倍系数平方和，截距不惩罚。预先固定此正则化强度。最低档预测收益固定 0，其他两档允许负值及非单调。两个 Adapter 各拟合 32 个斜率和 2 个截距，另存标准化统计、在线价格和题型对照。
4. `offline` 在每个开发组内一次性分配，动态规划状态为从每图 16 起累计增加了几次 48。每件可一次增加 0、1 或 2 次，最终严格用完 64 × 工件数。当前状态收益相同时依次优先 64、16、112。此方法需要整批无标签图像。
5. `online` 仅对当前图最大化预测收益减 $\eta k$，平手取便宜档。设三档收益为 $a,b,c$，两条临界价格为 $\max((b-a)/48,(c-a)/96)$ 和 $\min((c-b)/48,(c-a)/96)$。每条严格大于价格的临界值对应一次增加 48。训练区 N 件的 2N 个临界值取升序第 N 个与零的较大者，得到满足训练均值不超过 64 的最小非负价格。并列或无需加价时训练均值也可低于 64。开发组不重标定，记录实际开销。单图入口为 `choose_one(model, routes)`。

`model.json` 在读取开发特征前落地。开发特征仅按冻结清单中的图像及支持键取缓存，两组 `*.decisions.json` 都在读取开发预测进行评分前落地。开发标签只用于评分和单列的先知诊断。推理接口不接受题目、真实标签、候选回答或开发统计。

## 对照与结果读取

- `fixed16/64/112` 给出三档实测。目标均值 64 时相邻档混合退化为固定 64，另用 `random_ends` 将一半工件随机设为 16、一半设为 112。`peak_prior` 按两格均值将较高的一半设为 112。`field_only` 只看题型，用训练区三项平均损失分配每图合计 192，题型之间可不同。
- `offline_shuffle` 和 `online_shuffle` 各保留对应直方图。另用种子 20261228 做 1,000 次工件置换，给出平均损失和首符号准确率的置换均值与 2.5%、97.5% 分位点。`online_adjacent` 仅用于回顾比较，按在线实际总量在相邻固定档间随机分配，不使用图像。
- `oracle_ce`、`oracle_accuracy` 分别最小化真实损失、最大化首符号三问正确数，严格满足平均 64。`online_oracle_ce` 和 `online_oracle_accuracy` 按在线实际总量重算。先知只约束同图共档的策略，仅在各自目标上构成界限。分题结果、三问全对率以及只按题型选档的对照不能沿用这个界限。
- `policy.csv` 按组和策略列出各档**请求数**、均值、交叉熵、三题平均首符号准确率、分题准确率和三问全对率。`permutations.csv` 提供置换参照。开发组 `*.arm.csv`、`*.paired.csv`、`*.transitions.csv` 复用 [score.tables](../lt/score.py)，相对固定 64 按工件配对复抽 2,000 次，另查可见件、微小缺陷、正常误报及不可见件。这里的 `same_budget` 要求逐请求数量一致，平均相同的动态策略也可为假。区间以已选档为条件，不重新训练或分配预算。
- `*.curve.jsonl` 保留逐题三档成本、实际答案及 CE。`*.features.jsonl` 留有缓存键、缓存文件摘要及特征，`summary.json` 留有输入与输出摘要、实际 Adapter 权重摘要、原始及回放臂的首符号冲突计数。候选外作答计无效与错误。先核对源快照、清单、身份、支持、题序、选项、提示、实际视觉token 数及扣除待检后的序列长度，再接受评分。

**尚未量化**视觉塔、共享 wide 检索、特征统计、决策、离线整批等待、适配、prefill 的分项或同卡端到端 P50/P95。CPU 回放没有实测在线选档后的一次前向，不能据此推算加速。GPU 上另行实现特征提取时还须核对数值与价格附近的选档一致性。

## 复现与验证

`local-measurement`。gpu41，AMD EPYC 7742，CPU，PyTorch 2.4.1+cu121，NumPy 1.24.4。阶段 `smoke-passed`，最近结果 `passed`。评分代码 SHA-256 为 `22598ae02888d03e9943cf8e11a3157ec2551edb92499bb7a1f77473107a26f5`，测试代码为 `83ed1148e82c9ac0761ae18891a9fb7b0f8dd08ec815d046e074856b9cd74ecb`。在 E001 目录执行

```bash
source env.sh
timeout 600 taskset --cpu-list 12-15 "$LT_PY" -B -m unittest discover -s tests -p 'test_budget_curve.py' -v
```

初版 6/6 通过，补充与在线实际开销一致的先知和混合对照后 7/7 通过。测试临时文件自动清理，留存末次标准输出摘录。

```text
test_actual_spend_bounds (test_budget_curve.TestBudget) ... ok
test_dp_matches_exhaustive (test_budget_curve.TestBudget) ... ok
test_features (test_budget_curve.TestBudget) ... ok
test_label_free_controls_and_fit (test_budget_curve.TestBudget) ... ok
test_online_is_single_image_argmax (test_budget_curve.TestBudget) ... ok
test_per_question_target_and_oracle (test_budget_curve.TestBudget) ... ok
test_locked_scoring (test_budget_curve.TestReplay) ... ok
Ran 7 tests in 3.259s
OK
```

穷举核验平均 64 及任意可行总量的最优值，逐图与批量在线结果相同。合成反事实中替换开发模型输出，评分变化而模型及两组决策文件不变。混用权重与合法候选中首符号分数低于其他候选均被拒绝。另从 [route 缓存](../lt/routes_map_extract.py) 的 `panel()[:16]` 各取查询与首张支持，逐对调用 `image_features(Routes(q, [r])).tolist()`，汇为列表后按 `json.dumps(samples, separators=(",", ":"))` 编码的 SHA-256 为 `e1461cbe482801fb8fc6ee25c35c404d8dfb58fb15348d078570ff94fde45937`。前 16 件输入有限，最高两格均值与排序复算一致，首件两种尺度的普通合并误差与展开后直接复算之差均小于 1e−6。

正式评分由独立作业注册。以下命令模板在本次 CPU 验证中尚未用于真实三档作业。三个目录指向同一 Adapter 的完整评测作业，输出目录必须尚未创建。

```bash
source env.sh
timeout 1530 taskset --cpu-list 12-15 "$LT_PY" -B -m lt.budget_curve \
  --runs "$RUN16" "$RUN64" "$RUN112" --out "$OUT"
```
