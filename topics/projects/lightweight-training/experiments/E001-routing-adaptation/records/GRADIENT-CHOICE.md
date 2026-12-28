# A10 · 冻结选步与复查

2026-12-28 · gpu41 · Tier 3。本页记录[已冻结的比较](NULL-GRADIENT-EVAL.md)如何在 [E001](../PLAN.md) 执行。训练规则见[反向传播](NULL-GRADIENT.md)。预登记位于 `$LT_ROOT/scores/a10-prereg/`，方案和训练配置的 SHA-256 分别为 `0886097f6a21131f94875b2db5d78a8f98a4e5ec76c202e42b05a8ea2563f11d` 和 `7a40c49c76a58794e8a51a0ace0c194c6bcc00da79b1fc93ffd5538d457afc6f`。

## 两个阶段

1. [评测入口](../lt/gradient_probe.py)的 `plan(stage, arch, mode, step)` 生成单个作业。第一阶段为 `select`，遍历 `NETS × MODES × STEPS` 共 32 个候选。每项补 `init`，指向已登记训练分片中对应的 `step-00096.pt`、`step-00192.pt`、`step-00288.pt` 或 `step-00384.pt`。调度器补充 `parents` 和 `init_sha256`。独立进程调用 `precheck(c)` 后才能读取面板，随后调用 `evaluate(host, rows, c, out, start)`。沿用 [A7 行检查与 A6 三问前向](../lt/rate_probe.py)，仅在该次调用中替换准入检查。每件同一视角的三问一批，参考 16、待检 64 个视觉token，路由按面板内序号从零轮换 Global、DIV、Pool。
2. [CPU 选步](../lt/gradient_choice.py)调用 [训练审计](../lt/null_gradient.py)逐臂核对输入、梯度、优化器和权重。按调度前的作业 ID 与标签索引定位本阶段输出。A6 用[冻结选择](FIT-CURVES.md)的来源表，96 步读取 shared，后续读取 original。在两种网络上，96 步共享文件与各自原序训练的模型参数摘要应相同，容许储存文件摘要不同。选步只取 `a6_select` 的 576 件平均菜单 CE，严格相等取早。固定训练前 192 件另列 `training.csv`。两个原 CE 对照均须在这四点中选到 384。10 个独立选择、40 份来源和权重摘要随 `gradient_choices.json` 冻结。
3. 第二阶段为 `recheck`。先调用 `lt.gradient_choice.audit_receipt(path)`，仅对返回的 `required` 中非 `original` 项调用 `plan`，每个作业额外绑定 `fit_choice` 为该文件绝对路径、`fit_choice_sha256` 为其摘要。准入检查核对 `evaluations` 的标签与权重。相同步数只测一次。CPU 在打开复查面板前重算完整选步和来源，再对照 A6 已冻结的两份 384 步结果，逐件核验题号、参考、题面、位置、路由、输入摘要、答题和菜单损失。原始作业按 `sources.csv` 中的 run 在 `$LT_ROOT/runs/<run>/` 追溯。训练和续跑证据见 `branches.json`。

## CPU 命令

先完成对应阶段的评测与登记。下列正式评分命令在本次开发自查中为 `unverified`。各输出目录需新建。两个阶段间须保留选择文件和源码版本。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
a6="$LT_ROOT/scores/fit-select-20261228T070844Z-gpu41-b9e1d1ed-a373-465a-92fe-673b6a9fb7fe"
selection="$LT_ROOT/scores/gradient-select-$(date -u +%Y%m%dT%H%M%SZ)"
taskset -c 48-51 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1450 "$LT_PY" -B -m lt.gradient_choice --a6 "$a6" --out "$selection"
```

第二阶段复用上面的 `a6` 与 `selection`，在获准端点运行并登记后执行。

```bash
a6_recheck="$LT_ROOT/scores/fit-recheck-20261228T073035Z-gpu41-712305d4-d25e-4cb5-b16b-370d151c2958/summary.json"
out="$LT_ROOT/scores/gradient-recheck-$(date -u +%Y%m%dT%H%M%SZ)"
taskset -c 48-51 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1450 "$LT_PY" -B -m lt.gradient_choice --a6 "$a6" --out "$out" --recheck "$selection/gradient_choices.json" --a6-recheck "$a6_recheck"
```

## 读表

**workspace-inference**　主行在复查的 `comparisons.csv`，筛选 `policy=384`、`contrast=negative_minus_original`、`subset=visible`、`metric=conditional_per_question`，分别读取 m512 和 t320。每个真值可见件取类型、象限两道非空条件 CE 的平均，包括漏报件。其余分项沿用 [A6g](FIT-NULL.md) 的三问均摊，五项相加等于 `ce`。前三项相加为 `binary`，后两项相加为 `specific`。阴性组具体项为零。每件和每次重抽都检查总损失恒等式，绝对容限 1e−12。

- `points.csv` 列出各端点均值、分母、二值计数与区间。`singles` 为实际三问全对，`joint_strict` 为去掉空项后两个具体答案均严格胜出。`vis_alarm` 在可见件为召回、在正常和异常件当前视角不可见两组分别为误报。`type_null`、`loc_null` 单列可见件的实际空项回答，排除非法回答。`auroc` 用可见性 Yes 减 No 的候选分数，真值可见对两组阴性，平分计半。
- 差值一律为 after 减 before。二值直接配对的 up、down 分别计 0→1 和 1→0，误报率上升代表更多误报。交互为 (both − positive) − (negative − original)。`arch=t320-m512` 对同一变化取两网之差。`steps` 依次记录 after 和 before 的实测步数。各自选步的 `selected` 另报，可能混有不同训练曝光。
- 固定样本顺序和已选步数，按 24 个产品配对重抽 2,000 次，种子 20261228，95% 分位区间。区间不覆盖训练、选择和事后探索带来的不确定性。选择阶段的对应表只用于诊断。

## 开发自查

**local-measurement**　gpu41 CPU 48–51，工作树 HEAD `67c791f3f5a24d0a0986d26682d841d947ef2040`，新增文件未提交。下列命令已通过 [4 项评测入口测试](../tests/test_gradient_probe.py)与 [5 项选步和读数测试](../tests/test_gradient_choice.py)。合成样本覆盖两阶段隔离、同分取早、单件三问、归一化分母、漏报、选项并列、交互正负号、双向变化和证据变更。另核验冻结方案、A6 选择来源表、两网四步的参数摘要和原序控制源码。此次自查非独立，未运行 GPU 评测、真实评分或读取复查预测。实际结果以完成登记和输出摘要为准。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
taskset -c 48-51 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1450 "$LT_PY" -B -m unittest discover -s tests -p 'test_gradient_*.py' -v
```
