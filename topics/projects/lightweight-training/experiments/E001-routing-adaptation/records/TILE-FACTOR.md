# Z3 · 四块独立编码的定位损失来自哪里

2026-12-28 · Tier 3。[Z2](TILE-AUDIT.md) 单独分块待检图即大幅损失定位，固定池化也失效。[配置](../configs/z3.json)、[读取](../lt/tile_factor.py)、[核验](../lt/tile_factor_audit.py)。在相同 dev1/2、每件同批四问、首张整图正常参考池化为 16 个视觉token 时，待检 wide 64 由整图和分块两份缓存交叉组成。三个开关从左至右为第 16 块偏离选点、该位置的 merger 内容、E1-map 的八通道输入。0 为整图，1 为原尺寸 224² 四块。给语言模型的绝对位置跟随选点，原始视觉token 的抽取与 map 读取均使用选定的同一索引。MLP 不读 map，只需四格，map 路径八格。固定权重，全程缓存命中，不构造新的像素信息。

主要判别为只换内容 000→010 后可见件定位、去空具体首选、真象限相对最强对手分差及正常误报。若只换选点 000→100 已出现大损失，需重新检查选点几何；若主要是内容效应，则定点干预[位置可读方向](COORDINATE-PROBE.md)。换 map 只对 E1 有定义。报平均主效应、按加入顺序的 Shapley 分摊以及交互，用 24 个产品做配对重抽。MLP 只沿两因素平均，在统一计算中重复无 map 的数据后省略其零效应，不增加观测数。

[输入测试](../tests/test_tile_factor.py)与[核验测试](../tests/test_tile_factor_audit.py)用模拟特征复验 12 个组合，真实 384 件只读缓存对应两个 Z2 端点的参考、选点、merger 摘要完全相同。命令 `Z3_REPLAY=1 timeout 420 taskset -c 12-15 "$LT_PY" -B -m unittest discover -s tests -p 'test_tile_factor*.py' -v`，5 项通过，`$LT_ROOT/logs/z3-preflight-2.log` SHA-256 `2e7832ebf7340ed91d32a25ca7893b2e857e6d65dde106cf1619594ea5939652`。Z3 的正式端点要求四份 Z2 原始推理共 6144 问逐项一致，每个中间组合同时查原始特征、索引、位置和 map 摘要。下列为正式登记后命令，待运行。

```bash
source env.sh
mapfile -t D < <("$LT_PY" -B -c 'from lt.records import *; print(*labels(*(j["label"] for j in read(Path("configs/z3.json"))["jobs"])),sep="\n")')
out="$LT_ROOT/scores/tile-factor-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.tile_factor_audit --runs "${D[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## 正式结果与复核

2026-12-28 · gpu41 · local-measurement。[MLP](../results/z3_m512.csv)、[map](../results/z3_e1_map.csv)、[分摊效应](../results/tile_factor_effects.csv)、[交叉边](../results/tile_edges.csv)。S1/2-Z3-m512 和 S1/2-Z3-e1_map 均通过。上方命令已验证，实际 CPU 核为 8 至 11。输出 `$LT_ROOT/scores/tile-factor-audit-20261228T024358Z-gpu41-1fff1a8f-327c-4a84-a5b0-5ed2358ed960`，summary.json SHA-256 `18c0a381c190162e236c8adbdd2d1bedc050559ee340485a091efbde3743b9de`。

最初核验在 preprocess.json 的 roles 比较处中断。构造端为 Python 元组，JSON 重读为列表。保留变换及三因素原顺序，检查元组等于预定 ROLES 后仅转换为列表。旧评分程序摘要 `ea8d686b2d731dbed98ea0ad8dbc42526d3ef854657aadaf88a1a5e75a77e903`，修正后 `26d812b8dd899ba1775baccc60791f47a23183d3e854f8ea1b699fcedbd7558a`。三个测试通过，含错序拒绝，见 `$LT_ROOT/logs/z3-trace-retest.log`。从头复验，原始记录与 GPU 输入不变。四个 Z2 端点的 6,144 道题首符号及选项分数精确复现。两端选点和图像投影交换均由冻结缓存独立核对。

| 权重 | 唯一切换 | 去空定位 /192 | 实际定位 /192 | 可见报警 /192 | 正常 + 不可见报警 /192 |
|---|---|---:|---:|---:|---:|
| MLP | 整图原样 | 111 | 48 | 153 | 100 |
| MLP | 选点 | 108 | 43 | 155 | 103 |
| MLP | 视觉塔输出 | 36 | 3 | 182 | 160 |
| map | 整图原样 | 117 | 53 | 128 | 48 |
| map | 选点 | 111 | 49 | 127 | 47 |
| map | 视觉塔输出 | 36 | 5 | 170 | 124 |
| map | 比较分数 | 117 | 48 | 125 | 45 |

两组共 192 个可见件。只换视觉塔输出，MLP 去空定位救 8 丢 83，真象限相对最强具体对手分差变化 −1.184 [−1.423,−.932]，实际定位救 2 丢 47。map 对应救 7 丢 88、−1.400 [−1.688,−1.098]、救 1 丢 49。MLP 两组去空正确从 58→13、53→23，map 从 57→11、60→25。跨全部交换顺序的 Shapley 分摊，MLP 误差变化按去空定位正确率计算，视觉塔输出 −39.1 个百分点，选点 −1.6；map 的三项分别为 −41.5、−1.6、−.1 个百分点。相关干预改变的内容包括位置、上下文和视觉语义。先用局部象限目标检验错误去向，再由 Z4 和 Z5 分开测坐标读出和图像内部位置机制。
