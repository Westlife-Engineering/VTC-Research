# DScale4 · 原序 384 步后的四种配对续训

2026-12-28 · gpu41 · Tier 3 · [变换设计与 CPU 盘点](VIEW-DIVERSITY.md) · [训练入口](../lt/view_fork.py) · [单测](../tests/test_view_fork.py) · [DScale3 原序入口](../lt/scale_fork.py) · [计划](../PLAN.md)

**每个架构的四条轨迹共用 DScale3 的同架构 replay 对照。** 只让原序父快照之后的输入发生变化。沿用原 AdamW、学习率 0.0001、每步 8 件、每件三问候选交叉熵均值、每件一个待检视角和一个同机位正常参考。后缀正好 2,304 件，新增 288 步，累计 480、576、672 步保留候选快照。以下为配置和审计约定（workspace-inference）与 CPU 检查（local-measurement）。本文未执行任何宿主训练或质量评测，正式作业另查运行记录。

## 每个作业如何锁定输入

用 `DScale4-{view_arm}-{arch}` 命名，架构取 m512 或 t320。配置的 `view_fork`、`view_fork_sha256` 指向下表父目录的 `step-00384.pt`，`parents` 必须含对应运行 ID。每个父目录位于 `$LT_ROOT/runs`，索引锁见 [ORIGINAL](../lt/schedule_train.py)。仅用 `scale_replay_2304`，输入锁为 `cd73ab2a6cc753b001183fc8e5f1e64d0c1a34961a7efea594ed2b0d2c092573`。受控重用 train 照片，不读取任何其他角色。所用模型和数据版本见 [PLAN](../PLAN.md)。

|架构|父运行 ID|快照 SHA-256|
|---|---|---|
|m512|`20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8`|`dc97837aeb07c7564775af21797de06bc6b7610f89e0976d0a060f81fefc417d`|
|t320|`20261228T061046Z-gpu41-78674eeac3a843b9846614273001a9ce`|`e78e899279c38990cf35bbf2b535adf2517e35c9d4dbdca8e1a971f9ea13a78a`|

|view_arm|routes 循环|slots|相对同照片的父输入，训练时如何核对|
|---|---|---|---|
|route_plus|div、pool、global|[0]|三路向前轮换，待检特征必须改变，参考特征不变|
|route_minus|pool、global、div|[0]|三路向后轮换，同样逐件核验|
|support2|global、div、pool|[1]|仅用第二参考，参考特征必须改变。DIV、Pool 待检槽不变，单列 Global 的实际变化数|
|options|global、div、pool|[0]|两个视觉槽必须完全不变。重排后的有效候选目标依次改 2,264、2,304、2,304 次|

`precheck` 在工作进程打开指定清单前校验配置。只认四个臂，拒绝另训 replay。与原序配置逐字段核对，限制一次遍历、三问、步数、固定保存点、缓存命中、448²、16 层抽取、单张参考、待检 64 和参考 16 个视觉token。每个分片超时 1,740 秒，软限不高于 1,580 秒。启动时先按完整原序后缀比对每个原行，核对原路由和 `support120` 映射，再调用 [transform](../lt/view_diversity.py)。两架构同臂的 5,376 条紧凑 JSONL 训练事件顺序摘要一致。真实 stream.json 的普通 JSON 文件摘要在运行中独立记录。

## 证据和验收

- `fork.json` 记录原序证据索引、快照、优化器、调度器和变换内容锁、字母 token、实际初始状态与恢复逐项核验。原快照只读，新增快照绑定扩展 stream。options 与 replay 可能具有完全相同的 stream，故另锁变换后行摘要 `976927cb66a3cf275bf9b13cd5b6c8a273f13e03a5efe5550406b3d45d211743`。恢复前还要复核上一分片的候选与目标。
- `inputs.jsonl.gz` 保留题号、曝光位置、路由、实际支持照片、预算、锚点、来源、特征摘要、文本与图像合计长度、三题损失。`candidates.jsonl.gz` 逐题绑定候选 token、选项语义次序、目标下标和完整题面摘要。与原题的语义答案核对。按实际支持槽投影 [SL1](../lt/supervision_ledger.py) 的曝光记录，防止把第二参考误记为第一件。每次曝光有 64 + 16 个视觉token，三问复用视觉特征。按送入语言模型的三问累计，后缀预期待检 442,368、参考 110,592 个视觉token。
- `updates.jsonl` 记录逐步实际学习率、损失、梯度、参数与更新范数、相对更新量、单步耗时和峰值显存。每步核查冻结参数无梯度，分片末核查版本计数、缓存零写入、每件两次命中。`fork_delta.json` 记录父快照、每次保存的模型与文件摘要、参数相对父快照位移、分片实际曝光和变换次数。非候选中断点只用于恢复。
- 训练后用 `lt.view_fork.audit(job)` 从末段运行目录反向追溯，检查注册、源快照、恢复链、保存与每次更新。用梯度日志回推 AdamW 二阶矩并核对保存状态。返回摘要、证据、全轨迹更新、全轨迹曝光、后缀曝光。分段实测时间只累计新增步骤；不同硬件占用、缓存和审计开销均会影响速度。质量、路由优劣和泛化须另行评测。

## CPU 验证范围

合成测试继承 [DScale3 的微型夹具](../tests/test_scale_fork.py)。四臂均执行小张量前后向和保存，不加载真实宿主。用 options 比较连续与中断恢复状态，核对注册后审计路径的模拟回执、错误候选、错误快照、跨臂恢复、参考与待检特征漂移。真实输入测试对两份现有父快照和四种变换逐一重建序列，核验 384 步权重、优化器和调度器在 CPU 的恢复，以及父训练记录的题号、路由和支持映射。GPU 随机状态只核对保存字段，真实 CUDA 恢复由训练工作进程执行。

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。[训练入口](../lt/view_fork.py) SHA-256 `8fa959d800c2ab97a57b7abc2e9b3e698755ae9a0d0de35725b737bbe1ca576d`，[测试](../tests/test_view_fork.py) `900a844c38795791047fe2516c4a840d4842092dc7d4a7db23a971102510e5af`。三项 CPU 测试通过，原始输出 `$LT_ROOT/scores/view-fork-20261228T071130Z-9a289f7f-f501-4023-a672-f0201459fa27/tests.log`，SHA-256 `af1624f039b1b9b7f64f174a882e57c9508ddd551d4dc1abc2dfe65a16be4ed7`。先前分别执行的锁检查与合成运行在同目录 real.log 和 synthetic.log。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=''
D="$LT_ROOT/scores/view-fork-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$D"
DSCALE4_CHECK_TRAIN=1 taskset -c 12-15 timeout 1400 "$LT_PY" -B -m unittest discover -s tests -p test_view_fork.py -v 2>&1 | tee "$D/tests.log"
```

## 第二参考登记后的配置复核

2026-12-28 · gpu41 CPU · local-measurement。[主配置](../configs/view-fork.json) SHA-256 `db885bbd8347cc1a565a06a8dec026e9431394692b30ee058a6772dc1ecbdaf5`。只读合并 `common`、各作业字段与 [dispatch.materialize](../lt/dispatch.py) 的默认值，读取训练清单、环境指纹及父目录记录，逐项调用 `view_fork.precheck`。八个作业恰好覆盖四臂 × 两架构各一次，均通过。两个 support2 作业同时登记本架构的原序快照父运行和 [DScale4-cache](../results/runs/20261228T071918Z-gpu41-5184fe1b3d424d83a1081e4ef7c71fcf.json)。六个其他作业只列对应原序父运行。该检查未调用调度器，未实例化新运行的代码快照，动态字段 `commit`、`source_dir`、`source_hash` 用占位符。实际运行状态与源码锁以各自的注册记录为准。

缓存覆盖、CPU 选点差异、检查脚本与原始输出见[第二参考复核](VIEW-DIVERSITY.md#第二参考复核)。support2 的实际训练审计要把 `changed_refs` 与 `changed_global_queries` 分开。后者仅覆盖 Global 的 768 次曝光，按 GPU 实际槽摘要计数，不能直接沿用 CPU 数值。
