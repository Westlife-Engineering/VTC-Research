# X3 · 保持原位置的分层阅读顺序

## 设计与核验边界

**workspace-inference**　按原始网格自上向下扫描时，中间位置已能看到上半图的大量上下文，左右两半则更早交错。若定位依赖这种因果顺序，左右分块优先可能增加左右信息，也可能损失上下信息。先比较保留上下整块先后的 `quad`，再看保持半图内部原序的 `half` 和逐列的 `column`。这三组的反序配对检验左右方向；对原序、固定乱序的比较检验可用性与一般扰动。反序后若仅改变偏爱哪一侧而无真值收益，仍不能认定增强定位。

[scan_order.transform](../lt/scan_order.py) 在 `Host.pack` 后调用，签名与 [X1](SPATIAL-INTERVENTION.md) 相同。448²、视觉塔层 16、单张正常参考压成 16 个视觉token，待检图从 16×16 网格按 wide 选 K=16 或 64 个视觉token，合计送入语言模型 32 或 80 个视觉token。顺序变换只作用于待检部分，原投影、map 和原 M-RoPE 三轴坐标共同移动，保留文本、参考、选项及标注，模型权重不变。无像素镜像、重选或位置重编号。序列改变会一起改变因果可见前缀、相邻关系和距离，不能单独归因于某种注意力机制。

设原锚点为 `16*y+x`，以原序稳定排序。下表中“反序”只交换表内指定的单元，内部顺序保持不变。

| 策略 | 优先顺序 | 反序范围 |
|---|---|---|
| identity | 原网格先 y 后 x | 无 |
| column, column_rev | x 从左到右，每列从上到下 | x 从右到左 |
| quad, quad_rev | 左上、右上、左下、右下，象限内保持原序 | 右上、左上、右下、左下 |
| half, half_rev | 整个左半幅、整个右半幅 | 整个右半幅、整个左半幅 |
| random | 原序号 j 按 UTF-8 串 `X3/scan/v1/20261228/{K}/{j}` 的 SHA-256 升序 | 固定 K 上跨样本相同 |

X1 的 order_h 只改变相同 y 内的 x 先后。X3 的 quad 不跨上下半幅，half 与 column 跨上下半幅。乱序只用原序号，无布局与内容输入，单个固定置换仍可能碰巧偏爱某些顺序。

`return_meta=True` 返回 `(packed_new, meta)`。原 slots 保留完整来源，`input_idx` 对应原序，`permutation[j]` 指向新序号 j 的原序号，`inverse` 反向指回。每个来源为单格，`source_idx` 与 `rope_idx` 完全相同，`source_yx` 为相对网格坐标。实际位置等于 `origin+(0,y,x)`。每题保留两个跨度、参考索引、前后位置摘要、参考摘要和待检向量前后及实际逆置恢复的字节摘要。CPU/GPU 间传输与哈希属于审计成本，未测部署时延。

## 训练区结构重放

**local-measurement**　2026-12-28，gpu41 CPU，5 项测试通过。使用已锁 route 768 件的 [空间读出](SPATIAL-READOUT.md) 选点记录，核对缓存文件和键，重算 wide 原选点、参考池化、map。真实缓存搭配占位文本、合成坐标、将 map 写入前八维的测试投影，调用 Host.pack。768×2×8=12,288 份重排均经逆置逐字节恢复，参考及文本保持相同。全程无题目、答案、掩码、模型预测或额外拟合。仅验证结构与移动。

每件先计算跨两侧视觉token 对中左先、上先的占比，缺任一侧时跳过该轴。K16 左右有 764 件、上下有 748 件，K64 分别 767、768。逆序分母为 K(K−1)/2，步长为相邻视觉token 的曼哈顿距离，均先逐件平均。下表用正序 / 反序表示两臂。

| K | 策略 | 左先 | 上先 | 逆序比例 | 步长 |
|---|---|---|---|---|---|
|16|identity|.554|1|0|3.90|
|16|column|1 / 0|.551 / .547|.392 / .512|3.73 / 3.75|
|16|quad|.779 / .215|1 / 1|.105 / .160|3.64 / 3.74|
|16|half|1 / 0|.759 / .762|.208 / .259|3.49 / 3.59|
|16|random|.520|.494|.458|7.51|
|64|identity|.547|1|0|3.06|
|64|column|1 / 0|.540 / .546|.418 / .502|3.05 / 3.05|
|64|quad|.763 / .233|1 / 1|.107 / .154|2.60 / 2.64|
|64|half|1 / 0|.753 / .756|.224 / .269|2.54 / 2.59|
|64|random|.503|.549|.469|7.58|

K16 的 quad、quad_rev、half、half_rev 分别有 20、9、13、9 件与原序完全相同，K64 各有 1 件。固定乱序与逐列的逆序比例相近，但空间步长相差逾一倍。即使限制逆序比例，也需保留空间局部性这一混淆。

重放时在实验目录运行，D 取新建的独立目录。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export LT_SCAN_REPLAY="$D"
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_scan_order.py -v > "$D/replay.log" 2>&1
```

- 输入 `$LT_ROOT/scores/spatial-readout-20261228T002148Z-gpu41-b6a5dfda-1300-40cb-aa44-f437236a1c9e/route-inputs.jsonl`，SHA-256 `479d1c2372138ce39e5ae3a3f4092f358556955dd6f379cb9ac57363aeeaf126`。
- 输出 `$LT_ROOT/scores/scan-order-20261228T004115Z-gpu41-f474345a-55af-458f-9def-3cffc89c20bd/`，`audit.jsonl` 为 `3614fff3df1e12afe625179b847350f321abba8de7c84c4357bf288b5a398a60`，`replay.log` 为 `124d7b4c1b1f00ce3fa61fef181fcd147557519606975dcec51fb9ffe7f7e9e4`。
- `lt/scan_order.py` 为 `e3c6ed952ce68fe3b751b736ecf1e55030c07eafb00b86d0483b18b72463d4b5`，[测试](../tests/test_scan_order.py) 为 `62b967b7f3cd6c587010a217640d0549967c7b180183c170591c89b173ae1900`。复用 X1 摘要函数，`lt/spatial_intervention.py` 为 `61f0b083cc3c23d3bb8a802eb364bdc65d21bd0a8bb09bce6e103fc0c12222f4`。

## 独立评分与反证

[scan_audit.py](../lt/scan_audit.py) 锁定 [X3](../configs/x3.json) 和 [X1](../configs/x1.json)。正式命令在本记录核验时为 **unverified**。在实验目录设置 `X3_RUNS` 为八个已登记的 X3 目录数组，D 为新的 `$LT_ROOT/scores/scan-audit-…`。脚本根据配置自动定位四个同 K、同权重的 X1 原序父运行。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
timeout 1450 taskset -c 20-23 "$LT_PY" -B -m lt.scan_audit \
  --runs "${X3_RUNS[@]}" --out "$D" --bootstrap 2000 --seed 20261228
```

- **重放**　`replay.csv` 逐一比较 X3 与 X1 原序每个 K、每个权重的 1,536 道题，首符号编号、选项分数均须完全一致。复用既有登记、预测和选项顺序验证，独立枚举空间块重建排列，重算完整位置摘要，核对原槽来源与投影摘要，以及实际逆置摘要。X3 同工件、同模型同 K 的相同排列要求预测一致。CPU 无法仅凭摘要重新生成冻结投影后的 BF16 数值，依赖工作进程记录的前后逆置检查。脚本不重新调用模型。
- **分母与方向**　`effects.csv` 中 delta 为 b 减 a，按开发分组分别及合并报告，可见、正常、不可见三种分母分列。主比较 `identity→quad`，再比各反序到正序、乱序到有序、原序到其他顺序；另比 `quad→half` 和 `half→column`。用同一工件逐题配对后按产品整块有放回重抽 2,000 次，保留工件权重，取百分位 95% 区间。产品数小于 2 时区间留空。up、down 对二元正确性各为纠正和损失件数，对连续量各为增减件数。多种次要比较均为探索性。
- **定位**　可见时 `margin_h` 是真左右半幅两项分数的 logsumexp 减另一半幅两项的 logsumexp，`margin_v` 同理；两者均去掉无缺陷选项。`forced` 是去空四象限首选命中，按原选项顺序打破并列，`tie` 记录并列率，`forced_h/v` 取该首选左右或上下分量。`loc` 是实际生成首符号命中，`loc_h/v` 对空或非法均计错。负例仅检验原题正确性、报警与空答案，不构造方向真值。`moves.csv` 的 mirror、orth、diagonal 分别表示相对真象限只错左右、只错上下、两轴都错。
- **位置偏向与副作用**　`left_bias`、`top_bias` 是固定左减右、上减下的边际分，`forced_left`、`forced_top` 是去空首选落在左或上的比例。若仅出现固定侧偏移，或 `margin_h_minus_v` 的改善完全来自上下受损，均不足以支持左右读出增强。共同检查 `loc_gap`（最高具体位置分减空分）、实际可见性、类型、绑定和前三题同时命中 `three`。
- **扰动规模**　`order.csv` 给出每件的逆序对数和移动量。主分析 `match=all` 保留稀疏图中无变化的工件；`match.csv` 记录可见件中同图两策略各自相对原序的逆序比例严格相等和差不超过 0.05 的件数。`match=near` 按后者限制三组正反序、乱序对逐列正反序，规则在读取正式分数前固定。空子集不产生效应。该限制无法匹配被翻转的具体视觉token 对或步长，也会改变产品构成。
- **可追溯性**　`summary.json` 保存配置、输入、程序、输出摘要及身份重放状态。CPU 合成与配置检查命令为 `timeout 1450 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p 'test_scan*.py' -v`，不设置 LT_SCAN_REPLAY。10 项通过，另 1 项真实训练区重放已单独完成。合成包括 384 个虚构样本双组汇总、轴符号、截点、正反转与篡改。未用正式题目或预测校正指标。
- **local-measurement**　以上结构重放目录中的 `synthetic-final.log` 为 `a23e2bffe2c2b4880fd1fc95c964243636422f62ca4cfaa41102b9a8617fb716`，`lt/scan_audit.py` 为 `93d440f1fcd2d8c4fb8be60deccafeb23d3714ae630d542c58a6312b1c72378b`，[测试](../tests/test_scan_audit.py) 为 `b26e617c85fe10d71345049259d7f652a3ca0c5244727a0185048958a608bb46`。

## X3 正式结果

2026-12-28 · gpu41 · local-measurement。[各臂](../results/scan_order.csv)、[配对差](../results/scan_effects.csv)。S1/2-X3-16、S1/2-X3-64 均通过，四个身份端点与 X1 原序共 6,144 题的首符号、选项分数逐一相同。以下为 192 件可见异常，按产品配对重抽 2,000 次。负分差表示真侧相对另一侧的优势减小。

| 相对原序 | 待检视觉token | 权重 | 左右分差变化及 95% 区间 | 上下分差变化 | 去空定位净件数 | 实际定位净件数 |
|---|---:|---|---:|---:|---:|---:|
| 象限 | 16 | MLP | +.005 [−.027,.039] | +.019 | +3 | +3 |
| 象限 | 16 | map | +.007 [−.029,.045] | +.027 | +3 | +4 |
| 象限 | 64 | MLP | −.020 [−.070,.027] | +.027 | +1 | −1 |
| 象限 | 64 | map | −.033 [−.081,.013] | +.032 | +4 | 0 |
| 左半后右半 | 64 | MLP | −.061 | −.161 | −15 | −10 |
| 左半后右半 | 64 | map | −.073 | −.177 | −15 | −8 |
| 逐列 | 64 | MLP | −.115 [−.179,−.051] | −.324 | −26 | −10 |
| 逐列 | 64 | map | −.118 [−.174,−.065] | −.365 | −28 | −15 |
| 固定乱序 | 64 | MLP | −.059 | −.364 | −17 | −14 |
| 固定乱序 | 64 | map | −.106 | −.425 | −20 | −12 |

主对照象限分块的左右分差未见清楚增益。逐列时上下分差下降的区间为 MLP [−.497,−.165]、map [−.543,−.200]。去空定位各救 9 丢 35、救 11 丢 39。乱序同样破坏上下定位。限制在 92 件逆序对数量相近的可见件，逐列减乱序的上下分差分别为 −.157 [−.339,.020]、−.186 [−.384,.010]；逐列正反向近似匹配仅 50 件，左右差 −.040 [−.269,.199]、+.048 [−.187,.279]。不能认定扫描方向本身导致额外损失。保留逐列作为后续验证次序鲁棒性的扰动。

复验输入按 [配置](../configs/x3.json) 顺序取 8 个已登记目录，运行 `python -B -m lt.scan_audit --runs "${dirs[@]}" --out "$out" --bootstrap 2000 --seed 20261228`。输出 `$LT_ROOT/scores/scan-audit-20261228T023012Z-gpu41-dd15745b-5ab1-48bf-a435-f4c14a79b357`，summary.json SHA-256 `9d7a7c19ecff20104f662b41971d7a6963ae492949587eac6601ce1da1fdb1e3`。轻量配对表取 effects.csv 中 pooled、visible、原序或近似匹配或反序作基线的 margin_h、margin_v、forced、loc、three、top_bias、left_bias。分开发组、三状态及逐件布局见输出目录。
