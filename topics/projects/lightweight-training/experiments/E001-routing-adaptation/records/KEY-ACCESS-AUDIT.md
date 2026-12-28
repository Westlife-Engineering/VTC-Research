# K1 额外 48 个键的可读范围审计

2026-12-28，gpu41，Tier 3 本地 CPU 预检。配套 [配置](../configs/k1.json)、[审计](../lt/key_access_audit.py) 与 [单测](../tests/test_key_access_audit.py)。两种冻结 A2 末步权重 wide、full，各走 wide、div。每组原生 16 与 64 的预测来自配置中两个已登记父级，另行加载八份 K1 评估。只核 dev1、dev2 的 B4 四问，同机位第一个正常参考 16 视觉token。

## 比较口径

K1 固定待检 64 视觉token及其原始位置，核心恰为原生 16 的集合。后缀从待检视觉token区间结束起算，包括结束标记和随后文字。原始政策名表示限制施加在哪一段，表内主效应按开放读取的方向定义。

|政策|待检图内可读键|后缀可读键|
|---|---|---|
|dense|全部 64|全部 64|
|inner|核心 16|全部 64|
|tail|全部 64|核心 16|
|both|核心 16|核心 16|
|compensate|全部 64|核心 16，偏置 log(4)|
|rest|全部 64|其余 48|
|offset|全部 64|核心成员标记在有序 64 个位置循环移动 32 位|
|uniform|全部 64|全部 64，偏置 log(1/4)|

各段均受原有因果约束。有限偏置为名义倍率，归一化后的实际注意力份额未记录。inner 限制所有图内查询对非核心键的读取，非核心位置仍执行计算，含自身输入的残差可经开放后缀被读取。tail 限制后缀读取时，核心表示仍可能带入此前非核心的上下文。both 仍计算整段，不能视为部署提速。

`effects.csv` 的 before、after 对应一项成对比较的两端。令 D/I/T/B 依次为 dense、inner、tail、both 下的指标。

- `inner` 为开放图内读取的平均效应 [(T−B)+(D−I)]/2，`tail` 为开放后缀读取的平均效应 [(I−B)+(D−T)]/2。
- `interaction` 为 (D−T)−(I−B)。另报四个简单效应、同时开放 D−B、原生 64−16、各端点差，以及增益和错位对照。`up/down` 是逐件差为正或负的件数，直接二值命中比较时可读作救回和丢失。AUROC 无逐件救丢。
- 按开发组和合并组，基于同一工件集比较实际首选、三问全对、报警、可见属性去空第一、唯一最高、并列均分和分差。`vis_score` 为 Yes−No，`type_score` 与 `loc_score` 为最强具体项减无可见缺陷。`loc_margin` 为真象限减最强错误象限，`loc_truth_vs_none` 比较真象限与无可见缺陷。微小按 0 < mask_pixels × 400 < 1024²。AUROC 比较可见与正常、不可见、两类阴性合并，分数平局计半。按产品有放回抽样 2,000 次，所有政策共享抽样，合并两组时同一产品整体抽取。报告 2.5% 和 97.5% 分位，未校正多重比较。

## 端点和证据

`endpoints.csv` 分开比较原生 64→dense、原生 16→both。首 token 的整数 ID、候选 logits、条件首选、去空首选、无效回答、救丢及原生最高并列分别核对。候选 logits 差仅覆盖答案字母。前者引入显式因果掩码，后者还改变序列长度和被屏蔽位置的计算。两个比较都允许浮点差异。若某一指标的端点漂移接近观测效应，不能直接把原生预算差归因于额外键的可读性。

审计检查登记、退出状态、配置、源码与预测证据、冻结模型及题号。按 448 全局坐标重算位置摘要、提示长度和参考组。检查 16 核心属于 64、每个查询的合并特征摘要与原生 64 相同、政策元数据和读取集合与独立列表推演一致。`policies.csv` 按面板和路由报告重合度。原生 16、64 的两个完整张量哈希无法单独证明子集向量相等，这一检查还依赖 [key_access.apply](../lt/key_access.py) 中的在线严格相等断言。掩码本身与逐层注意力未落盘，执行路径由冻结源码和运行断言佐证。

## CPU 预检

local-measurement。历史四份 A2 记录通过，覆盖 384 工件 × 两路由 × 两预算的 1,536 份索引记录，跨权重一致。按真实位置推演 offset，在 dev1/dev2 与核心 16 的平均重合数为 wide 3.40/2.95、div 3.98/3.82，最多重合 10 个，无完全相同的集合。此对照仍保留部分核心信息。

证据目录 `$LT_ROOT/scores/key-access-9043df23-453e-4de3-bb9b-8f3a3693f22f`。`fixture.py` 复用历史原生 64 分数模拟八种相同政策，完整运行产品重抽，核对两个主效应、交互和 dense 相对原生 64 的点估计及区间均为零。`fixture.log` 和 `simulated/` 仅为统计功能测试。单测首次合成样本漏设 mask_pixels，补齐后四项通过，见 `tests-final.log` 和 `checksums.txt`。未读取正式 K1 预测，未运行 GPU。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base="$LT_ROOT/scores/key-access-9043df23-453e-4de3-bb9b-8f3a3693f22f"
export TMPDIR="$LT_ROOT/scores/key-access-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
timeout 100 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_key_access_audit.py -v
timeout 180 taskset -c 8-11 "$LT_PY" -B "$base/fixture.py"
```

正式调用待验证（unverified）。`jobs` 为八个已登记 K1 评估目录的 Bash 数组，顺序任意。使用新的直接子目录，`summary.json` 保存输出、脚本和证据摘要。

```bash
out="$LT_ROOT/scores/key-access-$(cat /proc/sys/kernel/random/uuid)"
timeout 1500 taskset -c 8-11 "$LT_PY" -B -m lt.key_access_audit \
  --runs "${jobs[@]}" --out "$out" --bootstrap 2000 --seed 20261228
```

## K1 正式读数

2026-12-28，gpu41，local-measurement。S1-K1-wide、S2-K1-wide、S1-K1-full、S2-K1-full 均通过。[单臂汇总](../results/key_access.csv)、[效应](../results/key_access_effects.csv)、[端点复核](../results/key_access_replay.csv)。八个父项按 [配置](../configs/k1.json) 输入前述命令，输出 `$LT_ROOT/scores/key-access-audit-20261228T021219Z-gpu41-ee43aba5-6436-4684-b59f-45c9e5e89625`，summary.json SHA-256 `eccdf783296d76359aa767b363c5a5437f8e9b2695cbb85cce3630650478352f`。下表合并两开发组，在 192 个可见件与 192 个阴性间计算 AUROC。前两列主效应按上节定义，后三列是同一图内读取条件下的直接比较。

| 训练 / 选点 | 开放图内主效应 | 开放后缀主效应 | 后缀已限制时再开放图内 | 图内全开时再开放后缀 | compensate 减 dense |
|---|---:|---:|---:|---:|---:|
| wide / wide | +.0252 | −.0556 | −.0032 [−.0151,.0085] | −.0272 [−.0525,−.0050] | +.0336 [.0096,.0620] |
| wide / DIV | +.0114 | +.0678 | −.0059 [−.0262,.0141] | +.0852 [.0479,.1276] | −.0624 [−.1032,−.0314] |
| Full / wide | +.0294 | −.0661 | +.0047 [−.0052,.0144] | −.0413 [−.0663,−.0187] | +.0459 [.0218,.0736] |
| Full / DIV | +.0055 | +.0643 | −.0122 [−.0303,.0077] | +.0820 [.0381,.1306] | −.0561 [−.0989,−.0174] |

**关掉后缀后，图内读更多并未稳定改善排序。** wide / wide 的交互 +.0567 [.0343,.0816]，后缀开放时，图内上下文对性能的作用更大。图内已经全开时，允许后缀直接读额外 48 个视觉token，对两种选点的作用方向相反。wide 的 16 个核心是高偏离位置，DIV 不保证这一点。

wide / wide 由 dense 换为 compensate，实际定位救 18 丢 10，三问救 11 丢 5，三问差 +3.13 个百分点 [−.52,7.29]。正常误报多 11 件，不可见多 8 件。Full / wide 定位救 14 丢 4，三问救 8 丢 5，正常误报多 5 件，不可见多 3 件。需按相同报警代价重新核验。上述偏置仍在长度 64 运算，不能宣称提速。

端点采用显式加性掩码。比原生 64，dense 在 6,144 个请求中有 72 个首符号变化，候选分最大绝对差 .375；比原生 16，both 有 65 个变化，最大差 .5。wide / wide 的对应 AUROC 差为 −.0003 [−.0035,.0030] 和 +.0007 [−.0021,.0033]，小幅命中差需保留数值路径影响。下一步 K2 在实际 16 及 64 输入上比较原生、显式零、图内乘 4、后缀乘 4、同时乘 4。
