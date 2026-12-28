# I1 接线、训练流与快照复核

2026-12-28，gpu41，Tier 3，本次仅 CPU。对照 [I1 设计](RECEIVER.md)、[迁移边界](CAIT-PROTOCOL-REVIEW.md)、[小试配置](../configs/i1-smoke.json)。静态复核和训练源 CPU 预验通过，GPU 作业待登记后用[独立审计器](../lt/receiver_audit.py)核验。

## 先核查机制

- [worker.main](../lt/worker.py) 的 receiver 分支先于通用 smoke、train、eval。每次复位种子，按 warm 原序、首张训练正常参考和三道单问运行。[receiver_worker.fit、predict、update_one](../lt/receiver_worker.py) 每件一次视觉缓存读取，教师与学生共用池化 16 个视觉token 的参考。Full 教师待检 256，前向无梯度、关闭 LoRA 和 MLP。学生一次三道独立问题，符号表 CE 只看备选项，前向 KL 看首回答位置 152,064 维全词表。联合损失相加，件内均值再除以 8。纯 KL 的 CE 使用已脱离反向图的学生输出。
- [Receiver.bind、enable、kl](../lt/receiver.py) 仅在此宿主实例的语言层 Q、V 临时挂钩，增量 dropout .05、缩放 2。每次学生前向核对 56 次调用。Q/V 覆盖完整序列，MLP 只改待检图。两者改变的信息范围不同。Q/V 秩 12/11、MLP-512、Q/V 秩 16/16 分别为 3,670,016、3,674,112、5,046,272 个 FP32 参数。评估在 [learn.evaluate](../lt/learn.py) 显式传入已恢复的独立模型，期间启用增量，仍按冻结宿主真实贪心输出评分。该接线本次只静态核查。
- 小试最初只复查末步载入，不能说明能否续训。现行方案保存第 0、1、2 步。移除第一次挂钩后重载，再恢复第 1 步优化器、调度器及 RNG，重做第 2 步，按 [continuation.same](../lt/continuation.py) 要求全部状态相同。另对比挂钩前后宿主全权重指纹。小试共 16 件正常训练、1 件身份检查输入、8 件恢复重放，共 50 次双图中的单图缓存命中。训练教师调用只计 16 次，另有重放 8 次及身份复查的额外前向。正式纯 KL 与联合臂各 768 次训练教师调用，Task 为零。

## 两阶段验收

1. 先读登记并核验 passed、配置、直接父项、模型和数据修订、精度、设备、证据、源快照。脚本冻结 receiver、receiver_worker、host、routes 全文件和 learn、worker、continuation 的相关函数，允许两阶段间增加无关接线。反序列化前核对所有输入和检查点 SHA256。小试三家族均纯 KL。正式 8 臂包括三家族纯 KL 与 Task，MLP 和小秩 Q/V 各加联合。每臂只认同家族小试直接父项，重审三份小试，禁止用其权重初始化。正式入口当前只验完整 0→96，若发生 resume，须先扩展分片证据链。
2. 唯一题面来源为 warm，SHA256 `4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632`。从已锁训练清单重新生成视图与预算，按题 ID、种子、原图与支持绑定。验证缓存键、张量类型与哈希，重算参考池化、待检原格、选择后特征哈希、原模板与各题长度和 M-RoPE。各臂严格比对全部布局；FPS 如 CPU 与设备的 FP32 排序不一致，先报差异格、停止验收。真实题文由清单、调用、题 ID 与位置共同追溯，日志未独立记录每个输入词 ID。
3. 每个训练教师摘要跨臂一致，教师长度等于学生长度加 256−k。首个完整更新前各臂 CE 一致，同一教师各蒸馏臂 KL 一致；同族正式纯 KL 前 16 件与小试逐件比对。由日志每题 CE 和 KL 复算目标、每步与总体均值。未保存逐题全词表向量，CPU 无法从摘要重新计算原始 KL。正式作业的冻结由源码、宿主参数标识与版本检查、无宿主梯度、增量快照白名单、同输入教师一致性共同支持。宿主全权重前后哈希只在小试检查。
4. 按种子 42 CPU 重建零增量权重，重载所有快照，含正式 0、24、48、96 步。比较同族各目标的初值和随机状态，检查 AdamW 参数数目、零权衰减、两矩、更新次数、3 步预热及余弦调度。首步 down 梯度为零，随后应非零。按 up/down 各自的日志 L2 范数递推二阶矩总和 `V[t]=.999 V[t−1]+.001 ||g[t]||²`，每个检查点与状态实值比较，相对容差 5e−5。小试相邻快照再按两矩与偏置修正重算参数位移，最大差要求 <1e−7。正式没有逐步存档，不声称每一步模型位移均被重算。
5. `summary.json` 包含宿主指纹、输入与源码锁、各臂指标、各步快照摘要及输出哈希，`views.jsonl` 存每件的选择、问题、来源和教师摘要，`arms.csv` 含对应父项。目标值的尺度不同，平均 KL 或联合损失不能直接比较答题质量。

## CPU 证据与命令

**local-measurement**。CPU 按五片原始 BF16 safetensors 的 729 个键排序流式复算宿主指纹，得 `6cdde93965ac34d3f2b603e5e2dbe8850329f60a84902909a426cdabdfa647c7`。小试前缀 grid/random/fps/full 为 7/5/2/2，两个 Full 是零基第 8、12 件，发生在首次更新之后。全量为 390/154/114/110，共 125,718 个待检视觉token，单件 29–256。120 个不同首参考的池化与独立分组一致。全部 768 件的原算子和独立 CPU 选择一致，选中索引顺序摘要 `4ce7e098166034994db50564404abd95bf82b74e269d5529e6ce1aa3e252e50e`。部署 16 属预算外推。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LT_I1_CPU=1 timeout 1500 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p test_receiver_audit.py -v
timeout 1500 taskset -c 12-15 "$LT_PY" -B -c 'from lt.receiver_audit import host_digest; print(host_digest())'
```

[单测](../tests/test_receiver_audit.py)含非法登记与配置、视图抽样、冻结和重载、人工 AdamW 状态与梯度反例、全部训练缓存。以下两条 **unverified**，仅在对应整组登记通过后使用。数组为原始绝对路径，分别 3 和 8 份，任意顺序。输出位于独立新目录。

```bash
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.receiver_audit --smoke "${smoke[@]}" --out "$LT_ROOT/scores/receiver-smoke-$id1"
timeout 1500 taskset -c 12-15 "$LT_PY" -B -m lt.receiver_audit --train "${train[@]}" --out "$LT_ROOT/scores/receiver-train-$id2"
```

本次五项 CPU 单测通过。日志 `$LT_ROOT/tmp/receiver-review-f0dd87e1-4fe3-4814-b360-ced6fc4038f9/review2.log` SHA256 `b880936c18db52ae48c0464661787d763178f0992fb9f99cd5f7bf18ccca82dc`。CPU 预验没有读取 I1 GPU 结果。

## 三份小试登记结果

**local-measurement**　2026-12-28 · gpu41。三种适配方式都完成 warm 前 16 件、每件三问、两次更新。待检视觉token 132 至 256，均值 203.125，正常参考 16 个。网格 7 件，随机 5 件，最远点 2 件，完整 2 件。逐件布局与 Full 分支核对通过。宿主训练前后参数摘要与磁盘来源相符，均为 `6cdde93965ac34d3f2b603e5e2dbe8850329f60a84902909a426cdabdfa647c7`。离开轻量分支后可重放原始端点。三份都从第 1 步重新载入并精确重放第 2 步，每份核验 50 次缓存命中。

|适配方式|可训练参数|峰值分配显存 GiB|
|---|---:|---:|
|视觉 MLP|3,674,112|20.805|
|语言 Q12 / V11|3,670,016|21.838|
|语言 Q16 / V16|5,046,272|21.880|

[小试账本](../results/receiver_smoke.csv)，命令和逐件证据在 `$LT_ROOT/scores/receiver-audit-smoke-20261228T050456Z-gpu41-adcd0d2d-2aae-4656-9952-319e0f186a4f`，summary.json SHA-256 `1153e37bbfd91fc04da93981be34a4a7e243e28f7e3a3bd39bba294726940643`。仅为 smoke-passed。下一步[八个训练作业](../configs/i1.json)从初始状态开始，独立记录正式全程开销。

## 八份正式训练验收

2026-12-28 · gpu41 · local-measurement。上述训练验收实际完成，含三臂小试的[训练账本](../results/receiver_train.csv)对应 `$LT_ROOT/scores/receiver-audit-train-20261228T055320Z-gpu41-0096ef2e-9bef-4041-a686-9e7a30e924de`，summary.json SHA-256 `26f6b4619725f1684dc20f978680691cf5dc4d6123b7c46c182aab31400fa488`。只取 96 步端点时，八臂均为 768 件、2,304 问。网格 390 件，最远点 114 件，随机 154 件，完整 110 件。待检视觉token 为 29 至 256，均值 163.695，正常参考 16 个。CPU 重建全部布局一致，宿主参数摘要一致。含蒸馏各有 768 次 Full 教师调用，纯任务各为零。纯任务三种模型全程训练 CE 均值 1.288、1.251、1.238，训练过程指标不代表端点质量。

[16 档](../configs/i1-dev-16.json)与[64 档](../configs/i1-dev-64.json)固定开发集和参考。16 档低于本轮最短训练长度，是预算外推，须分开报告。
