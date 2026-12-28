---
experiment_id: E001
topic_id: lightweight-training
title: 轻量适配后，哪些视觉证据仍值得保留？
stage: Tier 3 · 开发集路由与轻量适配
finding: 等步与各自选步可改变结构比较。降至 16 个待检视觉token 时 wide 比 DIV 少丢原有三问答案，仍需核对两类误报。
next_step: 本轮已暂停。保留专项时长、同产品误报与扩量数据的配对复核。
---

# E001 · 轻量适配后，哪些视觉证据仍值得保留？

**2026-12-28 · 本轮执行已暂停，GPU41 原占位已恢复。** 先看[一页结果与四份汇总](results/README.md)，再按需要查看[详细报告](REPORT.md)、[探索树](TREE.md)或[当前决定](../../STATUS.md)。

### 训练充分性与路由比较

[主计划](PLAN.md) · [训练样本](DATA.md) · [路由](ROUTING.md) · [损失公式](TRAINING.md) · [评测](EVALUATION.md) · [研究依据](../../literature/training-and-routing.md)

### 如何保存结果

结果入口只引用仓库中按研究问题汇总的表、图和说明。每次保留比较条件、分母、反例与不确定性。临时工作目录、单次作业路径和日志不作为索引。历史运行登记与冻结配置记录当时的执行条件，其中的路径不保证长期可用。需要重新计算时，先查原始材料是否保留，再核对其摘要。材料清理后仍可阅读和核对汇总值，但不能承诺逐题重算。

## 从主线开始实验

经授权同步后，先确认两端仓库、当前分支、HEAD 和未提交改动。GPU41 仅在干净且可快进的工作树上更新 `main`。核对来源提交属于更新后的主线，再从该点新建研究分支。已有研究分支续跑先核对其起点和未提交改动。出现分叉、同名分支或其他人的改动时保留现场，避免覆盖。记录 `base_sha`、运行提交与工作树差异。研究成果按授权经 GitHub 回收。

以下仅为首次交接示例（unverified），逐步核对后再继续。分支名可调整。

```bash
git status --short --branch
git rev-parse HEAD
git fetch origin main
git switch main
git merge --ff-only origin/main
git log -1 --oneline -- topics/projects/lightweight-training/experiments/E001-routing-adaptation/PLAN.md
git rev-parse HEAD
git switch -c gpu41/lightweight-training-e001
```

## 用哪些图，怎样出题

**当前只做 1-shot 与 2-shot。** 先读[固定正常参考协议](DATA.md#正常参考怎样锁定)和[强路由对照](ROUTING.md#强对照和-r69-的迁移)。单图指一张待检图，另带规定的正常支持。原模型、共享适配、专项适配及 Full 教师使用相同支持清单。

- **首选 GPU41 已有 Real-IAD。** 核对[发布修订和重划分](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/DATA.md) `6713deac4c5fb286c2139b2d674258a25af5ddde`。[历史训练池](../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md)的 18,499 件来自官方 train 与 test 重新分组，仅用于本项目监督协议。可从旧 S0 清单的 4,096 件中分层取小批。用训练过的 S0 选点时，优先另取它没见过的训练工件，或交叉拟合。
- **先锁角色后配对。** 同件五视角、重复图、编辑、改问和换序整组分配。训练池内区分预热、产生路由监督和专项训练的曝光，优先在预热没见过的训练件上估动作收益。开发、校准与正常参考各守原角色。按实物键和文件、RGB 哈希核对跨项目复用，保护封存复核、整类留出和 Fourier E003 的 B。公开母库与 MMAD 同源样本排重。
- **同图多题，每问独立。** 复用[可见性、八类缺陷和象限规则](../../../efficient-industrial-vtc/experiments/E002-defect-context/QUESTIONS.md)。本视角看不见缺陷的异常件单列，不能按整件异常强教该视角报错。类型冲突、位置含糊则跳过相应字段。联合题只组合有真值的字段。双件归属、工单题先用已知事实检查文字推理和答案唯一性。训练与评估换模板，真实、合成分报。
- **外部评测。** [MMAD 与四个母库](EVALUATION.md#冻结后用哪些数据)隔离训练、蒸馏、建库、校准和选型。只在 Real-IAD 出现潜力、锁定完整方案后送测。

## 模型、验收与成本

首选 [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)。先核[本机历史路径](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/RUNBOOK.md)。3B 可筛机制，标签与增益在目标宿主重算。聚焦视觉接口与单次 prefill，生成只服务任务打分。跨轮缓存与 decode 优化留给独立课题。

1. 先验恒等回放、硬选后实际长度、坐标、图像归属、非有限值、梯度与检查点重载。对照同输入逐项核对，确认只有目标模块更新。只缓存冻结部分，键含工件、权重、预处理、层位及精度。记录 Adapter 可训练量、有效训练步、梯度累积、峰值显存和教师调用。
2. 每批固定权重、题单哈希、选项顺序、预处理、种子、精度、后端、提示和判分器。核对 ID、分片和答案映射，无效回答计错。报告每题型正确率、同件单问均对与联合题正确、两图两序全对、救回与丢失。按实物聚类复查不确定性。正常误报与微小缺陷召回一起看，改模型或底层实现后用独立源域正常样本重校准，不从目标产品追加正常图，保留固定阈值读数。
3. 预算报告每张图进入语言模型的实际视觉token 数量分布，分别列出待检、参考和额外视觉token。记录视觉塔深度、提取层、查库、压缩和首次回答成本。按[历史设定审查](../../../industrial-ad-evidence/designs/assumptions.md)判断何时补查分辨率、层位、正常库和位置编码。优先选合理工作点，结果反常或排序翻转时抽查最可能改变结论的因素。
4. 正式提速另锁同一 RTX 3090 独占串行、B1、精度和后端、同输入清单、预热与重复次数。同步计 RGB 到首词，给 P50/P95 及同配置质量，区分冷启动与复用。测速 OOM 留证并停该配置，换配置另建对照。多卡训练与质量评估按实际空闲和显存调度。

## 授权启动后的运行约定

- **大范围、多短实验。** GPU41 共 8 张 RTX 3090 24 GiB，按实际可用卡调度。单个原子实验含保存退出不超过 30 分钟。按实测吞吐切分训练步、数据或候选，保存优化器、调度器、随机状态和采样位置，断点续接。一次尝试可在授权范围内串并联多个原子。本轮按用户最后指定的六小时期限收尾。
- **占位交接。** 先准备环境、数据、CPU 检查、调度与恢复。确认本人原脚本、锁和卡范围，首个 GPU 作业就绪时由单一调度者释放，复查空卡后立即派发并核验输出。失败、取消、空档或收尾无运行和就绪任务时先恢复并逐卡核实。避开他人任务和正式测速。[历史脚本](../../../fourier-anomaly-detection/experiments/E003-recursive-routing/records/DEADLINE.md) `bash ~/llava_latency_benchmark/benchmark.sh stop` 与 `start` 已在本次 B0 至 E1 交接时核查并使用，实时状态以每个分片后的逐卡记录为准。
- **磁盘与记录。** 各相关挂载点扣除在途与并发峰值后保留至少 30 GB。优先流式、分片和复用，自行回收本实验无依赖且可重建的暂存。权重、原始预测、日志与缓存放在运行时指定的仓外目录，不要求各机器使用相同目录。先核已有资产，确需补充时按授权处理。
- 按[评测](../../../../../protocols/benchmark-evaluation.md)、[时延](../../../../../protocols/latency-measurement.md)、[复现协议](../../../../../protocols/reproducibility.md)和[登记说明](../../../../../tools/README.md)记录父 Run、命令、配置、修订、样本、资源和原始证据。失败、中断、重评分均留痕。成果只经 GitHub 同步，提交与推送另按授权执行。
