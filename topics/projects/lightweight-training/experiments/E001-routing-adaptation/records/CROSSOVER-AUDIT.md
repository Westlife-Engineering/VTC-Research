# A5　同图两次训练的预算交叉审计

2026-12-28，gpu41，Tier 3 CPU 预检。[设计](../lt/budget_crossover.py) · [训练配置](../configs/a5.json) · [独立审计](../lt/crossover_audit.py) · [测试](../tests/test_crossover_audit.py)。本阶段核验已登记 A2 训练、流生成与合成统计。A5 真实训练及部署尚未在此审计中验收，不报告其效果。

## 识别问题与边界

**workspace-inference**　各臂均从同一个未训练 m512 出发，更新 3,674,112 个参数。每步 8 件，每件 vis、type、loc 三问，按件平均候选交叉熵，AdamW 固定学习率 0.0001。1,536 件按相同顺序两遍，共 384 步、3,072 次工件曝光、9,216 次答题。参考恒为单张正常图 16 个视觉token，待检图 wide 在语言模型入口取 16 或 64 个视觉token。配置中的 `k=64` 是分配前的默认值，实际预算按每件 `stream.json` 和 `inputs.jsonl.gz` 核算。

每个策略的两个字母依次表示第一、第二遍。l 为全 16，h 为全 64。a 的每一步用视角 ID 与固定种子的 SHA-256 在正常、不可见、可见三个层内排序，分别取 1、1、2 件用 16，余下四件用 64。b 刚好互补。该安排用到训练分层信息，部署做固定预算的原始路由。分层只保证三类数量，不保证产品、机位、缺陷属性或题目选项完全均衡。

| 量 | 定义 | 解释 |
|---|---|---|
| paired | (ab + ba − aa − bb) / 2 | 首要比较。每次更新的两预算件数和分层都固定，考查同一图跨次换档相对同档重复。 |
| blocked | (lh + hl − ll − hh) / 2 | 整轮换档。每步只见一档，恒档对照要跨两次训练才平衡总量。 |
| order | lh − hl | 高档在后减低档在后，同时改变第一遍，包含路径依赖。 |
| paired_minus_blocked | paired − blocked | 比较两种换档效应，保持各自重复对照。 |
| fresh16、fresh64 | A2-wide16 − ll、A2-wide − hh | 同步数用新件替换第二遍旧件。改变工件覆盖与难度构成，不能单独识别某个预算机制。 |

每格先独立算指标再做对比，包括 AUROC。部署交互统一为该效应在 64 档减 16 档。举例而言，order 的交互为正表示高档放在后面相对更有利于 64 档部署。可由初期预算、优化状态或样本难度共同造成。aa 与 ab、bb 与 ba、ll 与 lh、hh 与 hl 分别有共同前缀，附四个单独方向。按图分配的配对策略最终都保持相同边际曝光。不同问答仍会有不同数值轨迹，不能推出优化梯度冲突或墙钟加速。

## 证据与拒收条件

- 从 A5 的 16 份已登记且完成的推理目录定位 8 份唯一训练父项。每个策略两档部署必须读同一 `step-00384.pt`。复核配置、运行登记、证据摘要、源码快照、模型与数据版本、题面、分组隔离、权重和实际投入的视觉token。训练只接受原始 wide，不接受续训或额外特征。检查部署 B4 顺序、逐题题面与选项、全词表首符号及候选、原始槽来源、M-RoPE 与打包长度。历史 A2 额外路由也经逐题核验，效应只提取 wide、div。
- 独立重建视角分配，核对三问 ID 与支持、分层、CE、曝光和布局。每个 A5 预算的同图原始特征、来源和支持跨轮及跨权重相同。每 96 步检查权重与 Adam 一阶二阶矩摘要、调度器和递进。流哈希包含第二遍，不能直接用整份检查点文件摘要判断首遍权重相同。
- `prefix.csv` 检查前 1,536 件完整输入、4,608 个更新前 CE、192 个更新读数及 0、96、192 步权重与 Adam 矩。首个异常输入和 CE 按零基件序，更新按一步起算。A5 内共前缀的四对有差异时先打印异常并停止。与 A2 的四对有差异时保留明细及 `historical_prefix_exact=false`，相应新件对照失去完全同起点解释。每个 A5 策略也将首遍各件按实际预算分别与两份 A2 输入对照，差异数在 `summary.json` 的 `training[].a2_input_mismatch`。训练日志没有逐题原始梯度向量或实际位置张量，只能验证梯度范数、所存状态、输入来源与长度。
- `training.csv` 按 96 步输出两预算件数、三问平均 CE、梯度范数均值、打包总长和按问累计的视觉token。六个总预算平衡策略打包总量须相等，且等于 ll 与 hh 的平均。A2 每轮不同件，单独列出。历史训练索引取 [specialization_cost.csv](../results/specialization_cost.csv)。A2 两训练和四部署均按登记 ID 复核，不把复用当作新重复。

## 判读顺序

`primary.csv` 限 dev1+dev2 合并、wide 部署、paired 两档共 12 项。分别看可见组三问实际全对、实际定位、去空后类型与定位同时唯一最高，正常和不可见两组的 vis 实际误报，以及可见对合并阴性的 Yes 减 No 排序 AUROC（并列计半）。实际按全词表首符号计分。去空指标去掉无缺陷选项后检验具体属性，仍保留所有可见件。若只提高三问并增加阴性误报、去空与排序不支持，缺少改善细粒度识别的证据。

`brief.csv` 补充整轮、顺序、两类换档差、新件和预算交互。`levels.csv`、`effects.csv` 分 dev1、dev2、合并及两种路由。效果列统一 after 减 before，交互的两列是原效应。up/down 计工件差值正负，组合对比允许半单位，AUROC 不给逐件增减。`flows.csv` 仅对单臂配对给出可见三问救回与丢失，失败侧分无效、仅可见性失败、属性答空和具体答错。

主区间按产品整块配对重抽 2,000 次，另给独立工件配对重抽，单次抽样共用全部端点和部署预算。报告 95% 百分位区间，AUROC 跳过只有一类的重抽。主表附 12 项 Bonferroni 尾概率的产品分位敏感性区间，每尾约四次重抽，精度有限。其余对比均为未校正描述。单次训练与复用的开发数据不支持对新训练种子或未见产品的确认性推断。

## 已核验的历史端点

**local-measurement**　CPU 重读原始 A2 训练。前 1,536 件与 `a2_stratified_1536.jsonl` 文本逐件相同。两训练 0、96、192、288、384 步文件及优化器状态通过复核。四份旧推理的登记及配置经预检，未在预检中打开预测。以下均为 SHA-256，输入摘要为每件去 CE 后的完整输入摘要按序连接再散列。

| 训练 | 首遍输入 | 第 192 步权重 | 第 192 步 Adam 矩 |
|---|---|---|---|
|[A2-wide16](../results/runs/20261228T001635Z-gpu41-9639e334aa714cb5b2c4d55acf37d480.json)|`2c3a52f98849115e24596aa8190d06811a0769f2b05bb18a878cf2357ea29eab`|`1fce2b5d99a9d2ce61fbe27fdc99f699a959d874af034c53ee63ad27c4069ee5`|`f88527387672e632b5e76b8ddce3315b9bc3c8ebf95b0112b3fb98db8a6b4305`|
|[A2-wide](../results/runs/20261228T001635Z-gpu41-14e7e677382b426f89ace6e3cc7948c9.json)|`5086fdbbce45967a3b6a7af03e77505f3a49069b81de4d19a0868efdd799d048`|`9540350ac1e2cfd40cedcc13dd6c52cb8649d4372f14928208b0c2da585c24ef`|`5f1b2df765e262138807df30a205118b45355dd0497335df7f2af6f8ca4dd424`|

原始训练证据位于 `$LT_ROOT/runs/<登记 ID>/`。训练配置 SHA 为 `657308e7a03a035002d3076ea8c140db2bf382f1348094a60386d7a851002eae`，预算算子 SHA 为 `a81045f164dde556e5e8117de470960e0057a78cd057852cfbe173a425bf54c5`，审计脚本 SHA 为 `96485a349baf7d2bcbb87fbdabb9512989efa0967e43ec245050ada6ba1aaa85`。

## 复验

在 E001 下执行。8 项 CPU 测试通过，含真实训练清单的八臂共 24,576 项流与独立分配核对、两份历史训练重放、偏差注入、并列和配对统计。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
A5_TRAIN=1 timeout 1450 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_crossover_audit.py -v
```

正式审计 **unverified**。等待两份 `configs/a5-dev-{16,64}.json` 和 16 份 A5 部署全部登记通过。令 RUNS 是这 16 份原始推理目录的绝对路径数组，顺序任意。源码与冻结配置一并校验，输出新目录和各表哈希。命令不做登记。

```bash
out="$LT_ROOT/scores/crossover-audit-$(cat /proc/sys/kernel/random/uuid)"
timeout 1450 taskset -c 8-11 "$LT_PY" -B -m lt.crossover_audit \
  --runs "${RUNS[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

