# K8 · 训练目标、纯任务重放与部署配对审核

2026-12-28，gpu41 Tier 3，CPU 28–31。[方法与假设](HIDDEN-DELTA.md) · [参考张量验收](HIDDEN-REFERENCE-AUDIT.md) · [训练配置](../configs/k8-train.json) · [独立审计](../lt/hidden_delta_audit.py) · [负例与模拟](../tests/test_hidden_delta_audit.py)。

## 训练验收

1. 从已登记的 [K6-cross](../results/runs/20261228T050317Z-gpu41-6852ae5cef9e4c95b159dc3a554364ed.json)、[K8-ref](../results/runs/20261228T053341Z-gpu41-a0de8917bdb946f881dd4f993287df3f.json) 及其 A2-wide 第 384 步父项重建 tune 384 件。逐件复核三问题号、参考、长度、16 个核心视觉token、48 个外部供体、视觉缓存和写入位置。第 13 块从短序列区间 [41, 57) 采集，按同一网格索引映射长序列。重算已存 BF16 分片哈希与 FP64 单位方向。三问前缀相同，分析按工件计。
2. 训练入口核验已登记作业、源码快照、初值和优化器。8 个目标均固定 `core_context=cross`，每批 8 件，48 步。训练读取两图共 768 次，预探 24 件另 48 次，期望 816 次命中且零写入。每个训练作业读取已存参考，无在线教师前向。参考生成及梯度定标另计成本。原始 `stream.json` 与 K6 字节一致，检查点绑定的是含流摘要、模式和权重的 `delta.json`。
3. 用前三批的任务及 D 对输出投影的梯度范数中位数重算 `min(1, 0.30 × median(task) / (median(delta) + 1e−8))`。任务臂权重为零。复核各臂共同的梯度、初始损失与隐藏状态摘要，逐批列出实际目标梯度与任务梯度的夹角余弦、加权范数比和精确重放的题位数。首步 `predicted_up` 由独立梯度合成，`first_up` 来自真实联合反传。BF16 中间梯度的取整次序可能不同，二者仅作诊断。
4. 在 0、24、48 步检查冻结 m512 的四个权重、458,752 个可训练投影参数和 AdamW 的两个矩。逐批复算三问 CE、附加损失均值、总损失及梯度范数。首步 down 梯度为零，后续非零。纯任务臂与 K6-cross 比较 384 件输入和 CE、48 步 CE 及梯度、三份状态的权重和矩，要求精确一致。计时、峰值和检查点中绑定的目标摘要不参与此比较。失败时在 `failure.json` 保留原因和已取得的首处分歧，停止后续评分。
5. D 为归一化 open4 减 core4，U 为归一化学生减 short。用参考生成端的训练均能量 E 作统一分母。独立验证 `E × primary + 2〈D,U〉 = ||D||² + ||U||²`，其中内积和平方范数均取题位均值。对每臂另以实际目标 G 和独立记录的 target_dot 检验 `E × penalty + 2〈G,U〉 = ||G||² + ||U||²`。逐件复算目标能量和 Cauchy 界，common、spatial、direct 另查两内积之差，direct 还检查两种距离之差不超过长度漂移的平方根。`training.csv` 中 target_dot_max_error 是按损失展开重建的内积与实测值的逐件最大绝对差。近似比较相对容差 3×10⁻⁵ 或绝对容差 3×10⁻⁸。未保存完整学生张量，仍无法脱离生产日志独立重算学生隐藏状态和梯度。逐步在线误差还混有工件难度变化，不作固定验证集曲线。

## 部署验收

- 两份 K6-cross 与 16 份 K8 作业合计 54 臂，全部 B4，固定 16 个待检和 16 个正常参考视觉token 进入语言模型，另有 48 个供体参与读取。验证父项、终点权重、dev1/dev2、题序、选项、首符号、M-RoPE、实际长度及写入摘要。关闭写入的各臂应一致。每个模式的 aligned、native、显式零偏置和后缀乘四共用写入。K8-task 与 K6-cross 的全套条件须逐题复现。原生与显式零偏置的候选分数和首符号漂移单列，后缀乘四只与同实现的显式零作增益差。
- 主表固定原生 aligned 的 delta 减 task、null、permute。可见件分别报实际定位、去空后正确具体项唯一最高的定位和类型、两个属性同时唯一最高、三问全对。去空并列算失败。全表另列实际类型、可见和两类阴性的三种报警、干预与目标分解。训练方向取负称 `reverse_aligned`，部署改读后继称 `delta_reverse` 或 `task_reverse`，二者含义不同。
- `counts.csv`、`effects.csv`、`primary.csv` 按开发组和合并分列。合并分母为可见 192、正常 96、不可见 96。差为右减左，up/down/net 是同一工件从 0 到 1、从 1 到 0 和净变化件数。阴性报警增加代表恶化。按产品成组重抽 2,000 次，种子 20261228，保留产品内全部工件，区间为配对差的 2.5% 和 97.5% 分位，旁列逐件重抽敏感性。多重比较未校正，重复开发组只支持探索性解释。单一训练种子不估计训练波动。

## 训练区预检

**local-measurement**　2026-12-28。K6-cross 的 384 件、48 步和三份检查点通过复核，16 与 64 选点的 CPU 复算均无偏差。K8-ref 的第 13 块全部通过重建。E 采用生成端 FP32 记录的均值 0.04875252788。以下为对冻结 BF16 张量按 FP64 复算。88 个不可达位置分布在 57 件，均位于首个可读额外键之前。表中不可达能量以所有 6,144 个位置为分母，比例以该目标总能量为分母。三问只贡献同一工件内的均值。

| 目标 | 均能量 | 不可达能量 | 占该目标 |
| --- | ---: | ---: | ---: |
| task、null | 0 | 0 | 无定义 |
| delta、reverse | 0.04875253 | 0 | 0% |
| permute | 0.04875253 | 0.00058662 | 1.2033% |
| common | 0.01264496 | 0.00011872 | 0.9389% |
| spatial | 0.03610757 | 0.00011872 | 0.3288% |
| direct | 0.04885288 | 0.00000136 | 0.0028% |

**workspace-inference**　这些位置及更早的核心都没有可读供体，新增模块在这一前缀的写入与梯度为零，因果注意力也不能从后续位置补入。置换 `[10,13,0,6,9,14,3,12,7,8,5,2,15,4,11,1]` 完整保留图内均值及能量，但改变了有梯度路径的位置上可分配的目标能量。若 delta 超过 permute，仅凭该差不能把收益完全归于方向对准。该比例只量化目标能量，不是性能差的估计。common 与 spatial 在此有相同能量和相反方向，二者相加正好抵消。

**修正链**　合成高能量近重合样本使用平方和减去两倍内积时发生消减，FP32 差为 3.27×10⁻⁷，原相对容差因结果接近零而误拒。改为移项后对能量和比较。生产端后来加记未归一内积 target_dot，已锁定[算子](../lt/hidden_delta.py) SHA256 `a3531241305b08e64e4722f76a46e812b478a35b4b2e00564163bb564abbab2e`。七项 CPU 单测通过，覆盖所有目标及篡改内积、定标、失败定位、54 臂模拟、并列与配对净差。训练与部署尚未正式验收。

## 重放

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m unittest discover -s tests -p 'test_hidden_delta_audit.py' -v
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m lt.hidden_delta_audit --preflight \
  --out "$LT_ROOT/scores/hidden-delta-preflight-$(cat /proc/sys/kernel/random/uuid)"
```

正式两条命令均为 **unverified**。数组 `TRAIN` 为 8 个已登记训练绝对目录，`RUNS` 为 8 个 K8-dev 和 8 个 K8-gain 绝对目录，`K6_RUNS` 为 K6-dev-cross 与 K6-gain-cross 两个绝对目录，顺序任意。部署命令自动重核八个训练父项。

```bash
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m lt.hidden_delta_audit --train "${TRAIN[@]}" \
  --out "$LT_ROOT/scores/hidden-delta-training-$(cat /proc/sys/kernel/random/uuid)"
timeout 1400 taskset -c 28-31 "$LT_PY" -B -m lt.hidden_delta_audit --runs "${RUNS[@]}" \
  --k6-runs "${K6_RUNS[@]}" --bootstrap 2000 --seed 20261228 \
  --out "$LT_ROOT/scores/hidden-delta-eval-$(cat /proc/sys/kernel/random/uuid)"
```

**预验证据**　`$LT_ROOT/scores/hidden-delta-preflight-dfec99ba-91cc-4d1a-8019-4a4b6f5f4c47`，`summary.json` SHA256 `07ce30ec2395d5f85b6637af94b422531d4b7bb0acd1b88e75928d3a0b443052`，`targets.csv` SHA256 `070e39eb0e49bd97270bc695247249e119829818a4e1c5c93a10895665f9458b`。日志 `$LT_ROOT/scores/hidden-delta-preflight-633a501c-1da8-41bd-8215-ab66bc46fe28/{dot-tests,dot-preflight}.log`，同目录 `tests.log` 保留初版合成误拒。脚本 SHA256 `d6f60ba65935f29b9b6705e430756c9e1796d5072e5fdba8cb242a80b1a66f3c`，测试 SHA256 `821eaedf28cc0c4673db732ada811dd77b128886ec19823ff80ffc494533f374`。

## 八臂训练审计

2026-12-28 · local-measurement。[训练结果](../results/hidden_delta_train.csv)，原始轨迹与核对在 `$LT_ROOT/scores/hidden-delta-train-20261228T062105Z-gpu41-164862c2-6c94-4dd4-8fb7-0e35c7727c07`，summary.json SHA-256 `900b5bdff5e11633d085e98bdba0d3a524068eaf20dbd8c2e11ca25eec46a99c`。前两次 CPU 审计入口先因亲和性不符、再因线程数过多在加载证据前被拒，未产生统计。按上述命令使用核心 28–31、两个线程通过。K8-task 与 K6-cross 的输入、逐题 CE、每步梯度和存档权重及优化器完全重放。网络每次仅一个迭代轨迹，以下为 384 件样本在各自更新前的平均，不能当成统一终点的误差。

|目标|任务 CE|实际变化能量 / D 能量|与 D 内积均值|相对 D 的归一平方误差|
|---|---:|---:|---:|---:|
|任务|.9044|.7405|.00179|1.6670|
|真实变化|.9066|.3364|.00641|1.0736|
|约束为零|.907|.3197|.00138|1.2631|
|打乱位置|.908|.2656|.00281|1.1505|
|反向|.910|.2586|−.00175|1.3304|
|仅均值|.909|.2670|.00293|1.1468|
|仅空间|.908|.2918|.00500|1.0866|
|直接目标|.909|.3552|.00697|1.0693|

各非任务目标的系数相同，为 .109728。真实目标相对零约束的实际变化量相近，与 D 的内积更大，但仍未超过完全不改写的平均平方误差参照 1。由所有样本的内积均值除以实际变化能量均值，单标量线性拟合得到 .391，误差的事后下界约 .949。该数值把不同训练时点的隐状态拼在一起拟合，不能直接把它乘到模型输入上，也没有测量泛化。下一步 [K8b](../configs/k8b.json)冻结各 48 步终点，区分变化方向、共同分量、空间分量与实际缩小输入写入量的响应。开发答题另走[原生](../configs/k8-dev.json)与[增益](../configs/k8-gain.json)。
