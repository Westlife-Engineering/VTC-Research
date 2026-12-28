# Y1 · 单点等量替换的训练区输入与评分核验

[作业规格](../configs/y1.json) · [候选构造](../lt/exchange.py) · [核验实现](../lt/exchange_audit.py) · [独立测试](../tests/test_exchange_audit.py)

## 数据与顺序

**workspace-inference**　估计已冻结模型在相同工件、相同参考、相同待检预算下只换一个视觉token 时，原序与换序两套问题的收益能否被视觉特征预测。每个工件的所有替换、问题、权重和顺序必须在同一训练折内，避免用同一工件其他题的标签作捷径。单次变化包含换入、换出、局部位置与因果前缀一起变化。多次替换的联合作用尚未由此测量。

- 只读 route 训练清单，SHA-256 为 `0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a`。768 个不同工件，两片各 384 件。单正常参考取第一个训练支持，448²，层 16。4×4 均值分组得到参考 16 个视觉token。待检 wide 取 16 或 64 个视觉token，最终语言模型视觉输入总数分别为 32、80。
- 两个预算、A1 对应 m512 与 E1-map 对应 e1_map、两片共 8 个作业。每件依次是 wide 和 exchange_0 到 exchange_7，均为独立替换。原序可见性、类型、定位三题后，三题分别左移一个选项，保持选项字母顺序、题干与正确语义，重新计算目标和题号。每次微批 3。每片 3,456 个布局、20,736 个首符号。全体 165,888 个读数来自同一批 768 个工件。
- 预测阶段可读的视觉特征只依赖冻结的待检图、参考、预算与原选点。CPU 用实际题目与答案核验评分。可见性标签只用于限定去空属性指标的分母。不得把答案、掩码、工件名或题目身份写入选择器输入。训练曝光与正式泛化需要分别报告。

## 独立核验

1. 按清单校验工件唯一性、支持隔离和题目。独立重建换序题，与 worker 的 `both_menus` 比较 4,608 个题号及菜单。只读 B3 的 `panel-route.jsonl` 预测及相应登记、配置和校验记录，跳过其他数据分区。正式核验要求相同权重、视觉预处理、模型版本、模板、预算、批大小，原序 wide 的 9,216 个首符号编号、文本、候选分数和长度全部精确对齐。B3 组合批次的全局布局序号不同，Y1 另按每片从零开始核验。
2. 从冻结缓存读取底层视觉特征并验证缓存键。独立重建参考 4×4 分组、来源、锚点与 BF16 均值摘要。两权重必须共享原待检索引、来源、向量摘要和六个位置摘要，E1-map 独有比较信息。依据原网格和文本重新计算每题稠密 M-RoPE 摘要。实际投影输出由工作进程记录，CPU 只检查 E1-map 的投影摘要格式，不独立复算 GPU 投影。
3. 独立重建候选竞争、八个弱点的随机排列和 69 维特征。截点后两格、兼顾覆盖的两格、兼顾特征新颖性的两格、剩余位置随机两格均互斥，分别替换原集合中一个最弱八格内的不同位置。核对每个实际集合与替换索引、选择编号、特征摘要，每个 K 两种权重记录的 FP32 矩阵须逐字节相同。向下游提供实际矩阵。CPU 原始对照使用 `exchange.plan`，另以独立排序、特征和集合构造复核。
4. 跨设备容差固定为绝对值 2×10⁻⁵。记录的 E1-map 偏离值须逐格在此范围内，同一位置跨替换必须完全相同。由已观测 K+8 个偏离值恢复有序前缀和随机种子。未输出位置只在该容差内允许存在排名不确定性。逐项约束截点、加权优先级与换入名次上下界，累记 `threshold_near`、`weighted_near`、`rank_near` 和 `cpu_order_changes`，未出现的计数视作零。近分时只证实记录与误差范围相容。随机抽样、选点与两权重间特征同一性均无容差。
5. 逐题验证布局编号、题号、支持、提示哈希、选项、目标、长度、首符号编号和解码，合法字母对应的分数须为候选最大值之一。重算各作业分题正确数，检查无遗漏或多余记录，核对登记和输出哈希后写档。

## 接口与复核范围

`arrays.npz` 中的 `features` 为 float32，形状 `[2,768,8,69]`，依次为 K16/K64、清单顺序、exchange_0 至 7、`FEATURES`。其余五项共用 `[2,2,768,9,2,3]`，按 K16/K64、m512/e1_map、清单顺序、wide 及八个替换、原序/左移、vis/type/loc 排列。

| 名称 | 口径 |
|---|---|
| ce | float64。全部候选对数分数的 logsumexp 减真值分数 |
| hits | float32 0/1。实际全词表首符号是否为目标字母 |
| alarm | float32 0/1。实际回答是可见或具体属性，非法符号记 0，另计非法总数 |
| specific_ce | float64。仅 384 件可见样本的类型、定位，屏蔽无缺陷选项重算，其余为 NaN |
| specific_hits | float32。上述同分母去空首选命中，并列按当前呈现顺序取第一项，其余为 NaN |

每个去空数组预期含 55,296 个有效元素。`rows.jsonl` 保存工件及题号索引，`inputs.jsonl` 保存缓存键与摘要，`summary.json` 含源文件、输入输出、配置和轴约定。预检单独输出 `plans.jsonl`，标记 `preflight=true`，不生成可供拟合的预测数组。

在实验目录设置 D 为新的 `$LT_ROOT/scores/exchange-audit-…` 目录。正式命令需要八个已登记的 Y1 目录组成的数组 `Y1_RUNS` 和另一新目录 E。预检使用缓存、真实选点、池化和 map，在投影位置使用占位输入，不加载推理模型。正式命令本次仍为 **unverified**。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_exchange_audit.py -v
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.exchange_audit --preflight --out "$D"
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.exchange_audit --runs "${Y1_RUNS[@]}" --out "$E"
```

## CPU 预检与修正记录

**local-measurement**　2026-12-28，gpu41，CPU 20–23，CUDA 屏蔽。以下目录均位于 `$LT_ROOT/scores/`。本次未运行 Y1 正式 GPU 作业或正式评分。

- 初次只核候选和旧 B3 的日志为 `exchange-audit-preflight-20261228T005148Z-gpu41-b9630b4d-2a7d-4210-a0be-eaf0ce6c1281/check.log`。扩展核验的 `exchange-audit-preflight-20261228T005637Z-gpu41-14d21d74-8ecd-4e3e-ae4b-ba4820ff06be/unit.log` 记录了两个问题。参考取值误用嵌套列表索引，修订为显式二维整数张量。测试样例将一个非近分竞争位置推高，连带改变第二种竞争，修订为只交换近分位置。`unit2.log` 记录修正后重测。
- `exchange-audit-preflight-20261228T005833Z-gpu41-55c354dc-8fdf-4a0c-8da6-bc77d716ac25/preflight.log` 记录扩展输入测试第一次失败。两种权重模拟共用一个可变元数据字典，A1 混入 map，被独立核验拒绝。改成两次单独构造，正式工作进程原先即分开，无需修改。
- 最终复核目录 `exchange-audit-preflight-20261228T005848Z-gpu41-7c3981f1-8345-4e75-a390-6a477e4aab22/`。6 项合成测试通过。整套 768 个工件、120 个实际支持视角，两档合计 1,536 个计划、12,288 次替换全部重放。独立计算的 69 维 FP32 特征对比 CPU 工作路径最大绝对误差 0，参考池化与双分支输入核验均通过。训练区 B3 共 9,216 题通过身份、合法首符号、分数与长度预检。这里尚无 Y1 预测，不能据此宣称新旧输出一致。
- 在 768 件中，原 wide 前 K 相邻排名最小分差不超过 2×10⁻⁵ 的件数，K16 为 37、K64 为 311。第 K 与 K+1 名差不超过同一界限的分别为 9、11 件。这是 CPU 排序的敏感度范围，跨设备实际变化须由正式评分另报。
- 最终文件 SHA-256，`summary.json` 为 `ccdd99a774c5fba4f9f0911bc01aa855ef4ed5c0e907bb323488fb4714809b8b`，`inputs.jsonl` 为 `8019f500fac3b49fca00ef538c42d8c5a0e75ae67b3a85975c8f74f1b56c62a8`，`plans.jsonl` 为 `b990487eb576fe5360665b4dbe4d7b491ec0b770c68894991362b57f18bbca26`，`preflight.log` 为 `4818b6bc41d6928225a31dd22cef1dfffa9b6257d28ce2a01521632a8d60eeac`，`unit.log` 为 `a2db53083b6a248d014143863a6cced0b28d5ed2164d1b4bf454f55c88d7f252`。
- `lt/exchange_audit.py` 为 `4c6207aa12c54afd67ac4321255d40604a39ba5bdb7bb10148b307288afd4114`，`tests/test_exchange_audit.py` 为 `4f168dac5131f1ae60c4255bab0401702536e5ebd945e1be3c486f909b215e3a`。
