# V6 · 分别降低分数投影和内容投影的末段学习率

2026-12-28 · gpu41 · Tier 3。[探索树](../TREE.md) · [交换对照 V5](TUNE-EXCHANGE.md) · [配置](../configs/v6.json) · [实现](../lt/projection_decay.py) · [测试](../tests/test_projection_decay.py)

## 要检验的解释

workspace-inference。V5 只交换两个端点的参数。V6 检查在原轨迹上减小后段更新能否改善终点表现。以 V3 全池混排 v_peak 为主，v_delta 检查适用范围。每个特征各自从 144 步的完整状态出发，只重放该路径第 145–192 步。保留 192 步原始终点作逐项核对。

| 训练臂 | M 异常分数投影 | C 内容投影 | 对照意义 |
|---|---|---|---|
| KK | 恒定 | 恒定 | 重放原轨迹 |
| DK | 衰减 | 恒定 | 主对照 DK−KK |
| KD | 恒定 | 衰减 | 单独降低内容投影学习率 |
| DD | 衰减 | 衰减 | 与 KD 比较时看内容衰减背景下的 M 效应 |

按开发组分别核对同件可见三问全对、救回与损失，结合报警和误报。两路交互为 (DD−KD)−(DK−KK)。学习率干预会通过共同损失改变后续两路的梯度，即使另一支的学习率恒定，其权重也可能偏离 KK。若只在 DD 看到效果，保留两路共同变化的解释。只有一个混排序列和一个训练种子，不能据此解释所有顺序效应。

## 不变项与计划

沿用 [PLAN](../PLAN.md) 的宿主与数据版本，冻结 A1 m512 和 Qwen2.5-VL-7B-Instruct。Real-IAD 训练件清单 `tune_mixed_1536.jsonl` 的 SHA-256 为 `13dfc93d8a07eeda7d76285c0d97fd91d98ec143daedd37ced633b0ce87fc452`。清单中有两个候选参考，仅用第一个。448² 双图，quad 每件保留 64 个待检视觉token，正常参考 16 个视觉token。全流 1,536 件，重放末 384 件共 1,152 问。每件 vis、type、loc 等权的选项内交叉熵，按 8 件平均后更新。更新 [Comparison](../lt/evidence.py) 两支的 7 个 FP32 参数张量，共 774,848 个标量。M 含 down、up 的权重与偏置，C 含 content_down 权重、偏置和 content_up 权重。

恒定学习率为 0.001。第 i 次重放更新对应原轨迹的 144+i 步，衰减学习率为 `0.001 × (1 + cos(πi/48)) / 2`，i 从 1 至 48。每支均执行 48 次 AdamW，无权重衰减。恒定支有 48 次非零学习率，累计 0.048。衰减支有 47 次，累计 0.0235。最后一次仍计算损失和梯度，递增步数并更新一、二阶矩，衰减支的权重此步不变。累计学习率仅描述计划，另测实际位移。

## 父状态与证据

下表按登记 Run 定位 `$LT_ROOT/runs/<Run ID>/`，两份 `evidence.json` 的完整指纹见实现中的 `PARENTS`。训练用 `init` 定位冻结 A1，用 `projection_fork` 和对应 SHA-256 指定各自的 144 步状态。

| V3 全池父 Run | step-00144.pt SHA-256 | step-00192.pt SHA-256 |
|---|---|---|
| [v_peak](../results/runs/20261228T042332Z-gpu41-1e5ddc72844c48b4946a8f99efc511d5.json) | `2052f099cb775e70aece5af61c1745bd2abdee68efc0f4d44dc7b8b3b3b477d4` | `e3e7d233d6a9a57a48dc51ef859453c8f612a7acacc5eda5ad78d63891caeb43` |
| [v_delta](../results/runs/20261228T042332Z-gpu41-27969829a7984a418bbb88113ed257a6.json) | `9bb09e940d857bf0a3beddf2660589b98e016cd59dc9b5d52e8ccdbf7a96134a` | `0f805ad854b3f536aefb8a9f03cb0f885e14c2d1b1a85c3ec1e4f9cfde9426a7` |

local-measurement。两个父 Run 同源，快照索引 SHA-256 为 `48a0d1a2902969098e971d0b3d7a76f6c5c48034db906660eab5b97a1af9eadd`。已核对 host、routes、data、evidence、quadrants、locks 文件相同，worker 的初始化、状态恢复、优化器和损失等共用函数语法树相同。V3 的 learn.py 为 `c5bbb1b147b912a6bd5e1a626d79723cd57c789a052c46db96789b752eae323f`，预验版为 `518fda65dc1d9a1c582ecda6d65587835ca7bbaefc401f87a4c8e64429088010`。已比对 frozen_init、inputs、stream 和 train，V6 配置未开新增的条件化、额外内容、网格增强、预算交叉、隐藏状态监督等路径。训练入口独立，沿用原始输入与 Task CE 函数。

## CPU 预验

从 E001 目录执行。测试仅用合成小网络和上表的训练档案，不加载视觉缓存或宿主权重。测试输出到标准流。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
taskset -c 32-35 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 V6_CHECK_TRAIN=1 \
  "$LT_PY" -B -m unittest discover -s tests -p test_projection_decay.py -v
```

local-measurement。六项通过，含八份作业配置和两份真实父状态。清单、题目、支持、原逐件训练记录及两端保存状态均已核对。两条全流的 SHA-256 均为 `c2300faa5c2f16bea01944685bc73d2abb4e2dd4b281998e9171b0a2bdf6a63c`。CPU 恢复的权重、优化器、调度器逐项匹配。两个父 Run 内的 Python、NumPy、PyTorch CPU、CUDA 随机状态在两端分别一致。GPU 恢复和精确重放须另验。

- **已复查**。初版沿用完整记录等值检查，会误拒绝干预后变化的投影输出。核对 [Host.pack 与 slot_info](../lt/host.py) 后，衰减臂自 146 步只允许逐题损失和待检图的 `adapted_sha256` 变化。合成训练环节用原 learn.train 生成对照，逐臂改写并测试。首步或 KK 的投影后哈希变动、任一步的特征、额外输入、来源或位置变动均会拒绝。
- **已复查**。CPU 合成重放发现加载 Adam 状态时可能共享内存，原始二阶矩会被覆盖，导致末段梯度与二阶矩核验失败。恢复前深拷贝完整状态后，四臂均通过。独立的 48 步合成梯度测试验证恒定对照逐步匹配、分组学习率及零学习率时的状态推进。

## GPU 验收与回查

下列为验收约定。每个作业独立进程，`fork.json` 绑定父证据与恢复检查。先逐项核对完整单组状态，再对有衰减的臂按原参数顺序拆组，保留原始矩。若提前保存退出，记录为未完成，不作为 192 步对照。该入口仅接收原 144 步起点。

- `stream.json` 保留全流，`inputs.jsonl.gz` 与 `updates.jsonl` 只记重放段。前者 step 使用更新前计数 144–191，后者使用更新后计数 145–192。所有臂逐件核对输入，KK 还须逐题匹配损失，逐步匹配均值、总梯度范数和原日志中的 up、down 权重梯度范数。原日志未逐步保存完整梯度向量。衰减臂仅在首次更新前要求这些量相同。
- `updates.jsonl` 的 `groups.M`、`groups.C` 分别记录实际 lr、梯度 L2 和更新 L2，顶层 lr 沿用首组 M。用起始 Adam 二阶矩及逐步分组梯度推算末态，按相对容差 1e−4 复核。另在 `replay.json` 区分逐步更新范数之和 path 与相对 144 步的净位移 displacement。
- KK 末态逐项匹配 V3 的权重、优化器、调度器、随机状态、步号、架构和顺序摘要，`replay_exact` 必须为 true。衰减臂该字段为 null。登记后从 CPU 调用 `lt.projection_decay.audit(job)`，传入 Run ID 或绝对路径。它复核源快照、注册记录、完整输入与更新、终点回执和证据哈希，返回可序列化字典。正式 GPU 验收及开发读数在此预验记录中均为 `unverified`。

## 正式训练验收

2026-12-28 07:56 UTC · local-measurement。八个作业共 0.320758 GPU·h，每个 142.1–146.7 秒。每条后缀 384 个独立工件、384 张图、24 个正常参考工件的 113 个视角、384 份不同的压缩特征及附加输入、1,152 题，三问各一次，沿同一 quad 选点，待检 64 个视觉token。专项轨迹累计 1,536 个独立工件与图片、120 张正常参考、4,608 题。共享预热另计。每条后缀执行 48 次 AdamW，衰减组最后一次只更新优化器状态，未衰减组 48 次均更新参数。KK 两臂末态均与 V3 精确一致。保存原 192 步轨迹。

|附加输入|学习率|后缀在线 CE|M 净位移|C 净位移|
|---|---|---:|---:|---:|
|v_peak|KK|.93828|6.9956|4.4951|
|v_peak|DK|.92749|2.8434|4.0505|
|v_peak|KD|.92732|4.8386|2.3791|
|v_peak|DD|.93407|2.8497|2.3802|
|v_delta|KK|.92565|4.0288|4.6030|
|v_delta|DK|.92443|2.4133|4.5635|
|v_delta|KD|.92966|4.2217|2.3819|
|v_delta|DD|.92708|2.4243|2.3814|

workspace-inference。v_peak 只衰减 C 时，M 的净位移也少约 31%；v_delta 下对应变化方向相反。单组衰减与事后更换一组已学参数的干预不同。前者在训练中会改变另一组的梯度。以[固定开发重放](../configs/v6-dev.json)检验三问恢复，保留分组误报与定位核查。

原始调度日志为 `$LT_ROOT/logs/a7-train-v6.log` 中 V6 的八项。复核保存在 `$LT_ROOT/scores/v6-training-20261228T075541Z-a47007d6-0350-462d-9ec6-ba1e91a989c1/summary.json`，SHA-256 为 `ce6e20a1cfc411f13ac371c19572275b1eda04cc888f98ce0d6adb2197550204`。从实验目录运行，含各 Run ID、原始输入及更新摘要、模型与优化器复核、参数移动量和时间。

```bash
source env.sh
out="$LT_ROOT/scores/v6-training-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
echo "$out"
taskset -c 32-35 timeout 1440 "$LT_PY" -B - "$out" <<'PY'
from pathlib import Path
import sys
from lt import projection_decay as pd
from lt.locks import digest
from lt.records import ROOT, labels, read, new
spec = Path("configs/v6.json")
ls = [j["label"] for j in read(spec)["jobs"]]
assert len(set(ls)) == len(ls) == 8
items = {}
for d in labels(*ls):
    v = pd.audit(d.name)
    items[v["label"]] = v
    print(v["label"], v["replay_exact"], round(v["mean_ce"],5),
          *(round(v["groups"][k]["displacement"],4) for k in ("M","C")), flush=True)
out = Path(sys.argv[1])
assert out.resolve() == out and out.parent == ROOT/"scores"
out.mkdir()
new(out/"summary.json",dict(config=digest(spec), audit=digest(pd.__file__), results=items))
print(out, digest(out/"summary.json"))
PY
```

## 开发集重放

2026-12-28 08:40 UTC · local-measurement。两批各 192 件，分别有可见异常 96、正常 48、异常但当前视角不可见 48 件。均为单个 16 视觉token 正常参考、待检 quad 64 个视觉token，B4 单序。斜线分隔 dev1 和 dev2。可见三问按原生首符号，无空项双属性要求两个字段的目标都是唯一最高分。误报两列均指可见性题。

| 输入 | M、C 日程 | 可见召回 | 可见三问 | 去空严格双属性 | 正常误报 | 不可见误报 | 两类负例合并 AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| v_peak | KK | 37/47 | 13/8 | 22/16 | 4/7 | 4/12 | .736/.715 |
| | DK | 66/64 | 17/13 | 34/26 | 10/11 | 7/15 | .843/.785 |
| | KD | 57/61 | 24/13 | 34/25 | 1/9 | 5/10 | .845/.797 |
| | DD | 70/72 | 24/16 | 33/28 | 11/13 | 10/19 | .846/.798 |
| v_delta | KK | 63/60 | 17/16 | 28/21 | 6/9 | 8/9 | .838/.798 |
| | DK | 61/61 | 20/15 | 30/21 | 5/9 | 7/11 | .830/.791 |
| | KD | 68/65 | 25/17 | 33/23 | 7/10 | 6/7 | .833/.815 |
| | DD | 71/69 | 25/16 | 29/25 | 12/11 | 9/13 | .835/.800 |

- **主对照**　对 v_peak 单独衰减 M，三问改对/改错为 9/5 与 7/2。增益 +4.17、+5.21 个百分点，95% 工件配对区间为 [−3.13,+11.46]、[0,+11.46]。相对 KK 双组总共多 16 件误报。合并负例的 AUROC 增加 .1065、.0696，区间 [.0414,.1805]、[.0052,.1326]。v_delta 跟随该策略的 AUROC 反而变 −.0082、−.0066。后者与前者收益之差为 −.1147、−.0762，区间 [−.1879,−.0494]、[−.1402,−.0082]。
- **内容投影**　仅衰减 C，v_peak 三问改对/改错为 14/3、6/1，净增加 16/192，正常误报少 1/96、不可见误报少 1/96。v_delta 为 8/0、1/0，第二组增益集中在一件。严格双属性 v_peak 从 38 到 59，v_delta 从 49 到 56。与 DD 比，v_peak 的 KD 少 3 件三问、少 14 件正常误报和 14 件不可见误报。不能只按可见三问排序。
- **交互和边界**　v_peak 合并负例 AUROC 的交互为 −.1053 [−.1787,−.0395]、−.0687 [−.1345,−.0049]，两种衰减带来的收益有重叠。训练时只改 C 的学习率也让 M 的净位移从 6.996 减到 4.839。仅凭 KD 恢复不能判断恢复的能力由 C 存储。下一步按[V7 投影交换](DECAY-EXCHANGE.md)交叉验证。复用既有开发工件，单种子、单混排，区间未覆盖训练方差或多次探索。

[质量汇总](../results/projection_decay_quality.csv) · [并列敏感性](../results/projection_decay_quality_ties.csv) · [推理配置](../configs/v6-dev.json)。训练八个末段增量 .321 GPU·h，重放八次 .214 GPU·h。S1-V6、S2-V6 分别对应 `$LT_ROOT/runs/20261228T083921Z-gpu41-c525c0e1e5a94f33b7bb2df6db28f056`、`$LT_ROOT/runs/20261228T083927Z-gpu41-d621735bcdb84ff2ab8925be948bcd8f`，详见其 score 目录的 paired.csv、interaction.csv 和 summary.json。原始标识及证据摘要见 results/runs 同名登记。
