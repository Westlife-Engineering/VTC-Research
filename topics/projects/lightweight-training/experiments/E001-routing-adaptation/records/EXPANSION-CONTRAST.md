# DScale11 · 相同追加步数下，十种扩充相对原样重放的变化

2026-12-28 10:40 UTC · gpu41 · Tier 3 · CPU 二次分析。仅在 DScale3、DScale4 和 DScale7 都完成正式复查后，取三个验收目录和各自的 summary.json SHA-256 联合复算。沿用上游各自的主要比较，以下为新增的开发集探索。

- **已知边界**　[工件与机位](SCALE-RESULTS.md)已公开选步和复查，576 步新件相对原图重放的 CE 较高，672 步换机位的 CE 差值方向依网络而异。[同图训练](VIEW-RESULTS.md)已有选步读数，已见正向轮换在末步选步组的报警变化。已知 [DScale6](SCALE-DEPLOYMENT.md) 的部分分组部署结果。已有 [DScale7 方案](AXIS-EVAL.md)。本次尚未查看 DScale4、DScale7 的复查输出。同一复查组已在其他比较中使用。不得以联合表中的最优者作为独立验证，不据此重新选步。
- **同预算比较**　MLP-512 与 Transformer-320 各从自己的原序 384 步完整状态出发，恒定学习率 0.0001，每步 8 件各 3 问，每问待检 64、参考 16 个视觉token。主比较取 576 步，共追加 192 步、1,536 件次、4,608 题次。每种网络依次用 DScale3 的 camera、new，DScale4 的 route_plus、route_minus、support2、options，DScale7 的 coarse_first、coarse_last、factored、reword，各自减本网络 DScale3 replay。十种单臂均保留。核对父状态和已审计的逐步数成本账本，同一轨迹多次出现只计费一次。
- **主读数**　固定原题 a6_recheck 全部 576 件，单件三问平均候选交叉熵 CE，再按件平均。负差有利于扩充臂。按清单身份对齐全部终点，共享同一组 24 产品的配对整组重抽，NumPy default_rng，种子 20261228，共 2,000 次，与上游沿用相同的多项式抽样和子集归一化。单项区间取 2.5% 与 97.5% 分位。另给 20 项主比较的同时带，每次重抽分别求各差值减本项原样本差值，取 20 项绝对值的最大值，不作标准化。取这 2,000 个最大值的 95% 分位作共同半宽，点估计加减该值。分位采用线性插值。逐项交叉核对上游点估计、原区间和二元转移。
- **探索性读数**　同样计算固定 672 步和各网络各臂按 a6_select 独立所选步数的差。继承 384、480、576、672 步选步组 CE 最低者，同分取早。按同一复查面板计算可见 288 件实际首符号三问全对、去空后类型与象限均严格胜出、实际可见报警，正常与不可见各 144 件的可见性误报。二元读数列分母和重放到扩充臂的 0→1、1→0 件数，误报下降为改善。各读数给出 Transformer-320 的增量减 MLP-512 的增量，按同一工件配对。探索性读数只列单项区间。
- **归因限制**　672 步末段可混入产品构成差异。所选步数可以不同，报告各终点实际成本。等更新量仍有难度、机位、压缩输入、参考联动选点、菜单与问法、文本长度等差异。每个网络只有原训练种子 42，产品重抽只覆盖这批开发产品的抽样波动。共同半宽仅适用于本次固定的 20 项，无法覆盖前期探索、重复使用复查集及训练随机性。

## 冻结与复算

上文为 [workspace-inference] 预案。冻结文件 `$LT_ROOT/scores/dscale11-prereg/EXPANSION-CONTRAST.md` 的 SHA-256 为 `6a10807487125a6c98dd42f95e4d5d6445883dd0574b724301ec00e6f7c4fa42`。13:06 UTC 三组复查与成本表已验收，CPU 从已冻结输入复算成功。

[程序](../lt/expansion_contrast.py)读取三份复查摘要及其列明的选步收据、来源、训练分支和指标表。按 [DScale3](../lt/scale_choice.py)、[DScale4](../lt/view_choice.py)、[DScale7](../lt/axis_choice.py) 检查 SHA-256、决策与权重。按 [原始答题核验](../lt/fit_read.py) 检查运行登记和逐件工件、视角、题号、参考、输入位置、压缩特征、菜单、首符号及候选 CE。复查工件清单 `$LT_ROOT/manifests/a6_recheck.jsonl` 的 SHA-256 为 `6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2`。先按实际检查点核对各终点均值与计数，再按策略和网络核对原配对差、区间端点、转移及分母。均值和区间的绝对容差为 10⁻¹²。

- **primary.csv**　20 行。before 为本网络重放，after 为对应扩充。delta 为后者减前者。lo、hi 为原口径单项区间，sim_lo、sim_hi 为新增同时带。按预案顺序列出，保留全部方向。
- **exploratory.csv**　其余 520 行。interaction 的 before、after 分别为 MLP-512 和 Transformer-320 的增量，差中差为后者减前者。二元率以 0 至 1 表示，before_count、after_count 为命中或报警件数，up、down 为逐件增加、减少。三问、双属性与可见报警的 up 为救回，down 为损失。正常和不可见误报的 up 为新增误报，down 为消除误报。每个网络的 control_step 与 arm_step 指明实际训练步数。
- **cost.csv**　用[上游账本程序](../lt/scale_account.py)根据已验收分支和逐步更新日志核对 `results/scale{3,4,7}_ledger.csv`。22 条训练轨迹各列四步，共 88 行。按[成本口径](SCALE-COST.md)，每个检查点的 events、questions、视觉token 等为累计量。suffix_step_s 为从分叉至该步的更新计时。suffix_gpu_s 仅在 672 步列出整个后缀的进程秒。共享前缀、缓存与选步作业的成本另计。
- **sources.csv 与 summary.json**　每个实际复查终点使用唯一 Run ID，包含父项、权重、原始预测及布局摘要。原始文件在 `$LT_ROOT/runs/<run>/`，登记在 `results/runs/<run>.json`。summary 记录输入目录与摘要、命令、代码、输出摘要、共同半宽、去重后的既有训练后缀和复查成本。新增分析仅用 CPU。进程秒不用于推理时延比较。

### 调用

从 E001 目录执行。DScale3 使用[原复查](SCALE-RESULTS.md)的固定目录与摘要。D4、D7 分别指已验收的复查绝对目录，H4、H7 为各自验收时记录的 summary.json SHA-256。DScale7 已按[成本复算](SCALE-COST.md)生成相应账本。遇输入漂移或覆盖不全，程序停止，保留上游记录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/dscale11-XXXXXXXX")"
dscale11_cpu() { taskset -c 20-21 timeout 1400 "$LT_PY" -B "$@"; }
dscale11_cpu -m unittest discover -s tests -p test_expansion_contrast.py -v
D3="$LT_ROOT/scores/dscale3-recheck-20261228T091032Z-gpu41-465fa3ee-94bc-4657-b9e9-f9096671827c"
H3=4e520a6c587c30550dabdf8b20671ca4c5ec390a3d02f1ac08c03faf6ff0d046
D4="$LT_ROOT/scores/dscale4-recheck-20261228T125830Z-gpu41-cf842ae2-31bf-4360-b1da-82b28f2f2fb2"
H4=848c336db5d888060a9dc81b393c6bdf91ae7e0b2a42599c29114b16e5590e81
D7="$LT_ROOT/scores/dscale7-recheck-20261228T130418Z-gpu41-42eee420-54bc-4774-8be6-7a2d2fe020a1"
H7=f999b65a0b754efcff6460a9f51b235f4a09fe14f58262262900fcfa6983e181
OUT="$LT_ROOT/scores/dscale11-$(date -u +%Y%m%dT%H%M%SZ)-$(cat /proc/sys/kernel/random/uuid)"
dscale11_cpu -m lt.expansion_contrast --scale "$D3" "$H3" --view "$D4" "$H4" --axis "$D7" "$H7" --out "$OUT"
```

**local-measurement · CPU 测试**　2026-12-28 10:46 UTC，gpu41，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树增量。[八项合成测试](../tests/test_expansion_contrast.py)通过，覆盖三份上游比较函数的 540 项复算、按产品均值独立验证 2,000 次抽样的同时带、选步回退、交互符号、双向转移、越界或重复身份、布局变化、摘要与计数漂移、快照错配和共享对照去重。该测试日志在 `$LT_ROOT/tmp/dscale11-20261228T1040/tests.log`，SHA-256 为 `b9e7abeb0c6417a4ac0958fc8486cb7f657aa3bee44186bc547cd22172cefb5c`。本次仅验证算法和输入检查，未据此给出任务质量结论。

## 实测 · 追加相同的 1,536 件次和 4,608 问次

2026-12-28 · GPU41 · local-measurement。CPU 对 46 个实际复查端点逐一核对，20 个主比较与 520 个辅助比较全部和原配对读取一致。共用的后缀训练为 4.70650 GPU·h，复查为 1.44396 GPU·h，本次统计新增 0 GPU·h。原始运行和选步成本分别记录于各自实验。

![等步数下每种训练扩充方法相对于原图重放的损失变化与可见件三问转移](../results/expansion_contrasts.svg)

- **预设的 20 项同时带**半宽 .08344。两种网络各十项，未看到一项的整个同时带都低于零。只有 MLP-512 的新增独立工件相对重放，CE 上升 .099，同时带 [.016,.182]。截至 576 步，前 1,536 个后缀位置的产品、可见性、路由、题面和选项逐位置对齐。机位、缺陷类型、象限及实例难度仍可不同。另到 672 步才有产品配比的差异。这里的对照是从 3,072 件继续训练，和 768 件重复起步的情形不同。
- **单项区间与辅助指标。** MLP-512 的双轴监督相对重放 CE 差为 −.034 [−.068,−.003]，同时带 [−.118,.049]。在可见三问上却只改对 3 件，改错 18 件。Transformer-320 同一策略的 CE 变化 −.004，改对 4 件，改错 10 件。[直接与改写题面对照](AXIS-RESULTS.md)时可见象限 CE 也较高。
- [主比较](../results/expansion_primary.csv) · [辅助读数](../results/expansion_exploratory.csv) · [训练量与计时](../results/expansion_cost.csv)。区间只反映既有产品构成，对未能拉开差距的项目保留跨种子、调度和更长训练的复查条件。

- `$LT_ROOT/scores/dscale11-20261228T130609Z-78e26497-39b6-42d2-bb8a-15626e0a2ce9`，`aa33a444a7721007c16f2cd68e6b800468e9c436e23b205edfc986f29f12a715`。

```bash
dscale11_cpu -m lt.expansion_plot --source "$OUT" --sha256 "$(sha256sum "$OUT/summary.json" | cut -d' ' -f1)" --out "$TMPDIR/expansion_contrasts.svg"
```

## 配对条件更正

2026-12-28 13:12 UTC · verified。最初把 672 步的产品比例变化用于解释 576 步。按[逐位匹配约定](SCALE-FORK.md)重新读取 `scale_new_2304.jsonl` 和 `scale_replay_2304.jsonl`。前 1,536 个位置的产品与可见性全部一致，三道题的 prompt 与 options 也一致。机位有 160 个位置改变，类型、象限的 semantic_answer 各有 142、303 个位置改变。最后 768 个位置中产品有 299 处不同，可见性仍相同。修订本页和 [DScale8](RATE-SCALE-RESULTS.md) 的解释，计数和估计值未改。
