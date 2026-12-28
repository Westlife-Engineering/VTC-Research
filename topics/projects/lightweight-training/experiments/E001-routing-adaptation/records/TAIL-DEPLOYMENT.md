# A14b · 末段余弦在低预算下的变化能否跨初始化复现

2026-12-28 · gpu41 · Tier 3 · workspace-inference。已知 [A11 与 A11b](RECIPE-RESULTS.md) 种子 42 的部署差异。先固定比较，再增加两个初始化。只复用原有开发工件，不以开发读数重新选步、换路由、选配方或调阈值。

## 配对与指标

- 沿用 [A11 的部署协议](RECIPE-DEPLOYMENT.md) 和 [PLAN](../PLAN.md)。MLP-512、Transformer-320 各取初始化种子 42、17、2026，固定原序 3,072 件的第 384 步。各网络、各种子用同一前 288 步，后 96 步比较恒定 10⁻⁴ 与末段余弦到零。训练待检图 64 个视觉token。恒定有 384 次非零学习率，余弦有 383 次。这个对照也改变了累计学习率。
- 42 取 A11 已验收的 base 和 tail_cosine，回执 SHA-256 为 `fac07582e2a4ddfd5e01be0c1988accbc2584518b8a02037604ee23ea280ef83`。17、2026 的恒定取 A9，余弦取 [A14 的正式训练回执](TAIL-SEEDS-TRAIN.md)。按模型、初始化、父链、保存步、训练输入摘要和权重校验。部署统一推理种子 42。无需选步或复查文件。
- 每种权重在 dev1、dev2 同件评 wide 和 DIV。进入语言模型前，每张待检图 **16 个视觉token 为主，64 为辅助**，同机位正常参考 16 个视觉token。每预算新增 8 个部署作业。每件四问一批，核验全部题目、布局和首符号。计分只取可见性、类别、位置，按全词表贪心首符号严格匹配，菜单外记错。
- 主读数为 **可见件三问全对率的末段余弦减恒定**。两网络、两路由各报三种子和等权均值。并报可见性召回、正常件和异常件当前视角不可见的两类误报、实际类别与位置命中，以及去除空选项后真值严格胜出的类别、位置和两者同时胜出率。类别与位置均限可见件。误报越低越好。
- 合并 384 件，可见 192、正常 96、不可见 96。dev1、dev2 另列。先在同一件内对三个初始化等权求平均，再在各指标子集按产品整块配对重抽 2,000 次，种子 20261228，取 2.5% 与 97.5% 分位。合并主指标为 24 个产品。共同工件只计一次。区间以三套已训练模型为条件，未涵盖重新训练、选优或多重比较。分组共享产品，种子 42 已用于提出问题，须单看另外两种子的方向和得失。

## 命令与读表

[实现](../lt/tail_deployment.py) · [合成测试](../tests/test_tail_deployment.py)。正式生成和评分命令均为 `unverified`。从 E001 目录运行。须先有 `$LT_ROOT/scores/a14-training/summary.json`。生成命令只写两份配置，各自等待对应预算的作业通过登记。评分目录必须全新。

```bash
source ./env.sh
a14b_cpu() {
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR="$LT_ROOT/tmp" taskset -c 52-55 timeout 1420 "$LT_PY" -B "$@"
}
a14b_cpu -m unittest discover -s tests -p test_tail_deployment.py -v
a14b_cpu -m lt.tail_deployment --write-configs
# configs/a14b-16.json 和 configs/a14b-64.json 分开派发与登记
a14b_cpu -m lt.tail_deployment --budget 16 --out "$LT_ROOT/scores/a14b-16"
a14b_cpu -m lt.tail_deployment --budget 64 --out "$LT_ROOT/scores/a14b-64"
a14b_cpu -m lt.tail_deployment --budget both --out "$LT_ROOT/scores/a14b-both"
```

- `primary.csv` 提取合并组可见三问，`effects.csv` 列全部比较。比例单位为 0 到 1。before 为恒定，after 为末段余弦，delta 为 after 减 before。effect 为 wide 或 div 时直接比较该路由，change 先取 wide 减 DIV，再看路由差变化。arch 为 t320-m512 时，两个读数先作网络间差。两预算齐备时另列 k 为 16-64 的同件预算差。互作用均在逐工件配对后重抽。路由差变大本身不表示名次翻转。
- 各种子的直接比较列出原始命中或报警件数和逐件 up、down。对误报而言 up 是新增误报。交互及种子均值不报告二值转移数。seed 为 mean 表示固定三种子等权，分母 n 仍为工件数。
- `summary.json` 定位训练、配置、运行、预测及源码摘要。单预算独立核验本预算的 A11 旧部署和数值，双预算另对齐 A11 全部布局摘要。仅限原有开发工件的配对复核，不据此判断未见产品或端到端速度。

## 静态核验

2026-12-28 · CPU 自检，非独立复核。9 项合成测试通过，覆盖固定网格、父链和输入摘要、错配权重、推理设置、缺臂、实际回答、重抽分母、历史复算和交互符号。只读核对 A11 八个固定部署的登记与文件摘要，以及 324 条对应的历史效应记录。尚未以 A14 新权重生成配置、派发或正式评分。执行里程碑 `not-run`，最近运行 `n/a`。本页作为配置摘要的输入，正式结果另记。
