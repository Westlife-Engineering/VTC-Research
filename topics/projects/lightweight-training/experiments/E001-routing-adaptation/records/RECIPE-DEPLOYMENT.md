# A11 · 学习率和日程会改变部署时的路由排序吗

2026-12-28 · gpu41 · Tier 3 · workspace-inference。此页固定新开发端点评测前的比较。已知 [A6c](FIT-DEPLOYMENT.md) 在 384 步的开发读数。这里复用其开发工件，不能算独立验证。仅比较 MLP-512 与 Transformer-320。初值、原序 3,072 件及 AdamW 更新见 [A7](RATE-GRID.md) 和 [A8](SCHEDULE-EVAL.md)。未用复查、封存或新产品作选择。

## 对照与判断

对同一网络、待检预算，记配方 p 的路由差为 G(p) = wide − DIV。主指标为可见件三问全部实际答对的比例。下列四项分别算 G(p) − G(base)。base 为原序、恒定 10⁻⁴ 的第 384 步。每个网络都用自己的配方和权重。

|比较|p|能解释的范围|
|---|---|---|
|等步数调高学习率|恒定 2×10⁻⁴，384 步|同曝光下恒定学习率的影响|
|等步数末段衰减|tail_cosine，384 步|与基准共享 288 步。峰值相同，累计学习率和非零更新次数有别|
|A7 九选一|各网络从 3 学习率 × 3 步数选优|网格与步数一起变化|
|A8 四日程选优|各网络从 4 日程 × 4 步数选优，共同前缀复用|日程与步数一起变化|

固定 384 步的 5×10⁻⁵、warm_constant、warm_cosine 同列作辅助对照。固定步数均为 384 次优化器调用。两项选优仅认各自的选择锁，原规约和同分规则见 A7、A8。两次搜索共用同一批 576 件。禁止通过开发读数重新挑步数、学习率或日程。选中同一物理端点时共享一次部署，原样报告零差。不同的搜索空间不能据此比较搜索算法优劣。

- 每种配方报 DIV、wide 的读数与配对路由差，另报各路相对基准的变化。近等参数交互为 Transformer-320 的路由差变化再减 MLP-512 的对应变化。主指标越高越好。可见件类型、位置命中，去空后具体真值严格胜出的两种属性与两者同时胜出，全体三问全对，正常及异常件当前视角不可见的误报，可见性召回与三组 AUROC，三问菜单 CE 均沿用 A6c。CE 和误报越低越好。
- 先合并 dev1、dev2，384 件中可见 192、正常 96、不可见 96。各组单列，按指标子集内产品整块配对重抽 2,000 次，种子 20261228。主指标含 24 产品，dev2 不可见误报只有 23 个产品。每次保留块内全部工件和所有比较臂，AUROC 重算。取 2.5% 至 97.5% 分位区间。未校正多重比较，未包含重新训练和重新选择的不确定性。
- G 反号才记观察到次序变化。两端任一接近零、区间跨零或两组方向不一致均保留不确定性。两组有共同产品。差值变化本身不证明排序反转。保留改对与改错，交互的逐件增减不能当作救回与丢失。

## 部署与隔离

训练域选优的目标是三问菜单 CE，训练题面和训练参考，按件轮换 Global、DIV、均值，B3，待检 64 个视觉token。部署改为设计集题面与同机位 bank 正常参考，待检 16 或 64 个视觉token，参考固定 16 个视觉token。每件分别部署 wide 和 DIV，同件四问一批。第四问 binding 随原始记录校验，前三问才计分。采用全词表贪心首符号，菜单外记错。选优时未直接优化 wide 与 DIV 的三问全对差，不能由训练域更低的 CE 推断排名。

沿用 [PLAN](../PLAN.md) 的 Qwen2.5-VL-7B、Real-IAD、448²、BF16 SDPA 和 FP32 Adapter。复用 `$LT_ROOT/scores/a6c-deployment-20261228T073541Z-gpu41-d7f1a675-ef09-4aa8-a8a0-ab4e1bc34bbb`，summary.json SHA-256 为 `8d68e1d0cca90a20ce7063601ccdf9ce56e312c0601ba1cf462375269fe7400b`。A8 恒定重放须与原序终点模型一致。constant 全程与 tail_cosine 至 288 步均归原序。原序 96 步归 A1，共享历史端点按 A6c 登记复用。选择锁之外不读取训练域预测、选步或复查样本。仅通过默认 [lt.worker](../lt/worker.py) eval 路径补缺，禁用其他探针。注册、权重、题面、布局、B4 和公共基准复算任一不一致则暂停解释。

## 执行入口

[评分与生成](../lt/recipe_deployment.py) · [合成测试](../tests/test_recipe_deployment.py)。在 E001 目录执行。下列配置写出及正式评分命令为 unverified。RATE、SCHEDULE 分别使用已冻结的 rate_choices.json 和 schedule_choices.json 绝对路径。OUT 为 LT_ROOT/scores 下全新目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
a11_cpu() {
    taskset -c 52-55 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1420 "$LT_PY" -B "$@"
}
a11_cpu -m unittest discover -s tests -p test_recipe_deployment.py -v
a11_cpu -m lt.recipe_deployment --preflight
a11_cpu -m lt.recipe_deployment --write-configs
a11_cpu -m lt.recipe_deployment --preflight --rate "$RATE" --schedule "$SCHEDULE"
a11_cpu -m lt.recipe_deployment --write-configs --rate "$RATE" --schedule "$SCHEDULE"
a11_cpu -m lt.recipe_deployment --out "$OUT" --rate "$RATE" --schedule "$SCHEDULE"
```

固定组预检和生成可另加 `--part rate`、`--part fork` 或 `--part warm` 单独处理。输出 configs/a11-{16,64}-{rate,fork,warm}.json。提供两份选择锁的生成命令仅补齐缺失端点，按预算写 selected 分片，全部重复时无需新作业。正式评分须等所需作业全部成功登记。

- primary.csv 是合并组的四项主比较与近等参数交互。effects.csv 含全组和分组、全部指标。gap 为 wide 减 DIV，change 为相对 base 的路由差变化，wide、div 为各路相对 base 的变化。reference 为 m512 时计算近等参数交互。delta 总是 after 减 before。比例和 AUROC 均用 0 到 1 的单位。up、down 仅对二值指标统计逐件增减。
- counts.csv 逐物理端点列出分母、读数和二值计数。endpoints.csv 将逻辑配方对应到训练与推理登记。summary.json 保留命令、回执、程序、端点、布局及输入输出摘要。
