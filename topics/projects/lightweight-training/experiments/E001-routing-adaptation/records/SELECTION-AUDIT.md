# G1 · 新增覆盖能对应多少定位和报警变化

2026-12-28 · Tier 3 · [八份配置](../configs/g1.json) · [CPU 审计](../lt/selection_audit.py) · [测试](../tests/test_selection_audit.py) · [主问题](../TREE.md)

## 事后诊断（workspace-inference）

先看 `effects.csv` 的 `panel=pooled, k=16, subset=tiny, route=innovation`。固定权重，分别减 wide、knn4。重点读共享 MLP `g1q16_m` 与同预算专训 MLP `g1q16_ms`。另报全部阳性、两开发组分列、64 档及其他权重。每次一张待检图、一张锁定正常参考，四题 B4。待检 16 或 64 个视觉token，另有 16 个参考视觉token。每个预算四份权重，16 档末项为 ps、64 档为 gs，跨预算不能把同名 ms 当同一检查点。

1. `adapter=layout` 每图只计一次。原图 1024²，每 64×64 像素对应 16×16 网格的一格。选中格碰到任一前景像素记 `hit`，`mass` 是每件前景像素中被覆盖的比例，`half` 表示至少覆盖一半。`cells` 数直接命中格，`ring` 数前景格外被选中的八邻域格，重叠只计一次。`near_mass` 放宽到相邻一格，`near_only` 只碰到邻域。微小沿用问答口径，阳性面积 × 400 小于 1024²。该分母比训练侧 ≤1,048 像素宽。
2. 真实首符号按原题判 `loc/type`，`alarm` 是可见性回答 Yes，`singles` 是可见性、类型、定位三问全对。`forced_loc/forced_type` 在**全部阳性**屏蔽无可见缺陷后比较具体选项，最高分并列沿用原选项顺序，`forced_both` 要求两项都对。正常与不可见另报报警和无效符号。每项有工件分母、前后总和与均值、后减前和按产品配对重抽 2,000 次的 95% 百分位区间。训练波动和多重比较未计入。
3. 二值项的 `up/down` 为由零到一和由一到零的件数。`up_new` 仅计同时由未覆盖变为覆盖的救回件，`down_lost` 同理。若定位救回大多仍在旧覆盖内，首次覆盖便无法解释大部分救回。`flow.csv` 的 new、lost、both_more、both_less、both_equal、neither 六组互斥，分别为新增、丢失、持续覆盖且面积增减或相等、持续未覆盖。表内前后值均为件数。另列两臂均报警、均答具体象限两个重叠分母，仅供条件诊断。
4. `changes.csv` 给每件替换数量与净变化两侧的像素数，`footprints.csv` 给覆盖和邻域，`outcomes.csv` 给逐件回答指标。路由还会改变其他上下文和输入位置。网格覆盖只量几何交叠，视觉编码器有跨格信息，缩放也会混合像素。同步救回只能限制“首次直接覆盖”这一解释可涉及的工件范围，不能识别中介因果效应。

## 核验与复放

先核验八份成功退出且已登记的预测、布局及配置摘要，然后限 dev1、dev2。按视角审计四权重的索引、单一源格、特征摘要、题面与位置，核对同机位参考及 16 档在 64 档内的包含关系。按冻结缓存逐格核对选中原向量 SHA-256。用已指定的首张支持与待检图的第 16 块特征独立重算 wide，核对各 map 分支实际记录的 `selected_wide`，CPU 绝对容差 5×10⁻⁶。同格跨臂标量须完全相同，同布局的 map 附加特征摘要也须相同。CPU 未重放完整解码。所有检查通过后才读取冻结阳性对应的掩码，按清单 SHA-256、面积和四象限交叉验证。无重选点或调参。

G1 正式命令已执行并复核。`RUN_DIRS` 为八个绝对路径，`OUT` 取独立新目录。原始输入和输出摘要见 `summary.json`，缓存摘要和逐件误差见 `cache.csv`。

```bash
source env.sh
OUT="$LT_ROOT/scores/selection-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.selection_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

**local-measurement**　gpu41 CPU 预检证据在 `$LT_ROOT/scores/selection-check-20261227T224916Z-gpu41-7a7154b3-9f0e-4fb4-8df7-87a6e57ec8fd/`。旧开发臂 E2-B1-map（`20261227T215041Z-gpu41-4f869ae0965a488aa2439fa1b922f168`）只验证读取和几何。384 份查询源特征与布局一致，wide 最大绝对误差 5.96×10⁻⁷，192 份阳性掩码均通过，见 `dev-cache-02.log`。五项单测见 `tests-02.log`。八份模拟作业的相同选点和答案在所有对照下差值及区间为零，见 `simulation.log`。

## 正式复放

2026-12-28，gpu41 CPU，local-measurement。原始目录为 `$LT_ROOT/scores/selection-audit-20261227T225706Z-gpu41-a5b07191-5606-4a69-9e39-5aae1b8104ce/`，其中 summary.json 的 SHA-256 为 `ef3a3197f96772eaf81b61bb05cedab236143bf4b17617f5972c10fb61892406`。记录精确输入 Run 与源文件、输出文件摘要。384 个查询、192 个阳性掩码，缓存逐项重算与 map 实际偏离上限相差 6.56×10⁻⁷。工件级结果保留在运行端。

[按分母对齐](../lt/selection_summary.py)读取已冻结输出，重算原两个分母，逐项对照原始配对结果，再补充与训练区一致的 ≤1,048 像素子集。执行 `"$LT_PY" -B -m lt.selection_summary` 生成[紧凑计数](../results/coverage.csv)。两开发组不共享工件，合并仅用于这一诊断，按产品重抽保留产品内的对应关系。置信区间来自开发集，未计训练和筛选不确定性。
