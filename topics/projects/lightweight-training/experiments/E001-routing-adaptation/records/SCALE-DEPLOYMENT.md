# DScale6 · 扩充训练后 wide 与 DIV 的开发排序

2026-12-28 · gpu41 · Tier 3 CPU 准备 · workspace-inference。此页在新增开发评测前固定比较。已知 [A6c](FIT-DEPLOYMENT.md) 的开发结果。复用同一批工件、题面、正常参考和原序 384 步权重。dev1 和 dev2 已被多轮开发使用，共有产品，结论只适用于这批已接触的开发工件。封存工件、外部评测和新产品均不进入。无需训练域选步，不读取训练域选步或复查预测，不根据开发读数换步。

## 固定训练终点

MLP-512 与 Transformer-320 各按下表部署。沿用 [PLAN](../PLAN.md) 的 Real-IAD、Qwen2.5-VL-7B、448² BF16 SDPA、FP32 Adapter。训练用 64 个待检视觉token、16 个参考视觉token，8 件一步，三问候选交叉熵，恒定学习率 0.0001。以下为协议预期，完整训练链须经相应分叉的审计通过。两个网络单独绑定原序 384 步存档，跨架构不共享权重。

|配置组|模式|固定终点|变化与对照|
|---|---|---:|---|
|base|A6c 原序新件|384|3,072 件，复用每网络两个预算的 4 次历史评测|
|[dscale3](SCALE-EVAL.md)|replay、camera、new|672|从原序追加 2,304 件次，依次为同图重放、同件换机位、独立新件。后两者分别对 replay|
|[dscale4](VIEW-EVAL.md)|route_plus、route_minus、support2、options|672|同一批重放分别换训练路由、正常参考或选项顺序，均对 dscale3_replay|
|[dscale5](LARGE-EVAL.md)|replay、camera、newnormal|1,152|从 dscale3_new 追加 3,840 件次，后两者对 dscale5_replay，并列 newnormal 对 camera|

换机位可能同时更换参考图和位置标签。DScale5 的 9,216 件次在 replay、camera、newnormal 分别来自 5,376、5,376、6,336 件。额外正常件不能解释为新增异常标注。各模式对 base 的变化同时包含训练步数差。DScale6 只用末步，DScale5 的 1,056 步主比较仍按原[训练域预注册](LARGE-EVAL.md)解释。

## 部署与比较

- 每个训练终点分别评待检 16 和 64 个视觉token，每件都用 wide 和 DIV，第一张同机位 bank 正常参考固定 16 个视觉token。dev1、dev2 各 192 件，每件一个视角，B4 同时前向四个独立问题。前三问计分，binding 仅校验。采用实际全词表贪心首符号，菜单外记错。训练时的路由、第二参考和选项变化不带入部署。
- 主读数为合并 192 个可见件三问全对的比例。记 G 为 wide 减 DIV，按网络、预算分别报告各追加策略相对同组 replay 的 G 之差，以及 Transformer-320 减 MLP-512 的对应交互。也报告各终点相对 base 的路由差变化、各路绝对读数变化及分组读数。差值变化不直接表示反转。须看两端的 G 是否异号、区间是否跨零、两批是否同向。不给重复开发比较独立检验含义。
- 辅助指标沿用 A6c 的可见召回、类型与位置命中、去空后真值严格胜过其他具体选项的两种属性及两者同时胜出、正常和不可见件各自的误报、全体三问全对及候选交叉熵、可见对两类阴性各自及合并的 AUROC。召回和误报都按实际回答 Yes 计，误报与损失越低越好。每项按工件成对，逐产品、分 dev1、dev2 及合并列出。分批及合并区间按指标子集中的产品整块配对重抽 2,000 次，种子 20261228，2.5% 与 97.5% 分位点。AUROC 每次重算。逐产品只给描述性配对差。未校正多重比较，未覆盖重训不确定性。
- 实际开销按登记进程分别列出历史和本轮评测、训练分片与共享父代。前向包含第四问，历史评测可能含额外路由，计时含模型加载和缓存读取。训练与评测进程不当作无缓存在线时延。预缓存和空闲时间不在进程统计内。
- 复用 `$LT_ROOT/scores/a6c-deployment-20261228T073541Z-gpu41-d7f1a675-ef09-4aa8-a8a0-ab4e1bc34bbb`，summary.json SHA-256 为 `8d68e1d0cca90a20ce7063601ccdf9ce56e312c0601ba1cf462375269fe7400b`。核对登记、训练续跑链、末步模型摘要、开发身份与支持隔离、提示、首符号、布局摘要和 A6c 路由差复算。输入或公共对照不符则停止。

## 命令与结果

[配置与评分](../lt/scale_deployment.py) · [CPU 合成测试](../tests/test_scale_deployment.py)。在 E001 目录执行。下列真实预检、写配置、评分均为 `unverified`。每个训练组可在对应末步全部登记后单独预检和生成。生成只写缺失文件，同名内容不同则停止。真实派发另由调度器执行。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
dscale6_cpu() { taskset -c 32-35 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1440 "$LT_PY" -B "$@"; }
dscale6_cpu -m unittest discover -s tests -p test_scale_deployment.py -v
for part in dscale3 dscale4 dscale5; do
    dscale6_cpu -m lt.scale_deployment --part "$part" --preflight
    dscale6_cpu -m lt.scale_deployment --part "$part" --write-configs
done
```

每个预算各写 `configs/dscale6-{16,64}-{dscale3,dscale4,dscale5}.json`，三组每份分别 6、8、6 个新任务。共 40 个新任务，另复用 4 个基线。每个 OUT 变量须为 `$LT_ROOT/scores` 下全新目录。分组评分可选，DScale4 评分还需 DScale3-replay 的开发任务通过。最终评分从原始登记重算所有配对，无需先运行分组评分。

```bash
dscale6_cpu -m lt.scale_deployment --part dscale3 --out "$OUT3"
dscale6_cpu -m lt.scale_deployment --part dscale4 --out "$OUT4"
dscale6_cpu -m lt.scale_deployment --part dscale5 --out "$OUT5"
dscale6_cpu -m lt.scale_deployment --out "$OUT"
```

- `primary.csv` 为合并可见三问的同组重放对照。全表 `effects.csv` 中 gap 表示路由差，change 表示路由差之差，wide、div 表示同一路由的变化。control 为对照策略，reference 为 m512 时表示架构交互。delta 为 after 减 before。二值指标的 up、down 表示逐件增减，仅直接命中对比可解释为救回与丢失。交互的逐件增减仅表示差值变化方向。
- `counts.csv` 给出每个物理端点和分母，`products.csv` 列逐产品路由配对，`cases.csv` 留存每件的双路结果以定位正反例。逐件表留在执行端。`endpoints.csv` 对应登记与权重，`cost.csv` 按运行编号去重，`summary.json` 记录路径、配置、输入输出摘要和训练链。
