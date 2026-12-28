# U1 · 只改变正常参考图的 16 个视觉token

2026-12-28 · Tier 3 · [配置](../configs/u1.json) · [参考选点](../lt/paired_reference.py) · [复核](../lt/paired_reference_audit.py) · [测试](../tests/test_paired_reference_audit.py)

## 两道核验

1. **同一待检输入。** 限 dev1、dev2 共 384 件 B4。锁定八份 U1 及四份 [G1](../configs/g1.json) 成功目录、登记摘要、模型、冻结权重、模板、参考身份及原始证据。在每个 16/64 档、每个权重内核对八种布局的待检图索引、来源、原向量、map 附加输入和适配后输出。跨权重要求待检原向量及位置相同。每题核对选项、ID、首符号和完整 M-RoPE，另把参考坐标统一到固定序列，检查其余位置一致。参考锚点变化时，完整 M-RoPE 允许随之改变。M512 基础臂没有单独保存适配后摘要。
2. **历史重放。** 每个预算和权重的 `ref_pool` 与 G1 的 `wide` 检查同一支持、布局、长度及原始输入，再对齐四题共 1,536 条预测。任一首符号 ID 或候选 logit 不同，会保留 `replay.csv` 和 `summary.json` 并报错。正式判分仍走原评分器。

## 参考内容的独立复算

从两组冻结的待检图及各自首张正常支持缓存读取。每图两档均按记录的 wide 偏离排序，同分按光栅顺序，前 16 个位置及分数须相同。下列操作均独立重建来源，在 FP32 求分箱均值后转回原精度并逐张核对特征摘要。

- pool 的 16 个 4×4 分箱使用左上锚点和整箱均值。grid 在每箱内取偏移 (2,2) 的原值。aligned 取待检图前 16 个对应坐标，offset 横纵各循环平移 8 格。
- shuffle 保留 aligned 锚点，取值按光栅序循环平移 8 个位置。blur 保留锚点，读取各自固定分箱均值。同箱多个锚点会读到完全相同的内容。
- match 在四个查询子块各自的最佳匹配中取最低相似度。ring 排除中心，按照八个方向把邻格的单位向量拼接、缺边补零，再做余弦比较。使用独立 FP64 实现，按查询偏离顺序逐件检查记录的供体在当步可用位置中达到最优。分数与最优差容限 5×10⁻⁶。若高精度重算与原分配不同但落在容限内，记 `cpu_diff`，后续步骤沿用原供体占用。碰撞数按去重前独立首选重复数计算，另报 CPU 重算值。若出入大于有近并列的查询数则报错。近并列存在时，不能确认 GPU 并列次序完全一致。

## 如何读结果（workspace-inference）

`spatial.csv` 与 `means.csv` 在两权重共用布局通过核验后，每视角只计一次。`source_area` 是参与取值的不同来源格数除以 256，`anchor_bins`、`source_bins` 分列锚点与供体占用的分箱数，`bbox_area` 是锚点包围框格数。`distinct_values` 数不同供体列表。与待检图重合数分别依据位置和来源，在统一坐标系比较。覆盖反映几何范围，不能保证对应结构、有效信息量或真实注意力相同。

`paired.csv` 对 pool 和 aligned 分别做同件对照。看真实首符号定位 `loc`、屏蔽无缺陷后具体象限首选 `forced_loc`、回答具体位置 `loc_response` 和可见性 Yes 比例 `alarm`。前后计数、升降件数与差值同时保留。微小为阳性面积 × 400 小于 1024²。合并两开发组另列各缺陷码，缺失取 `code_QS`，表面划磨取 `surface_HS_CH`，不外推到全部纹理异常。其他代码不强行归类。同产品整组配对重抽 2,000 次，95% 百分位区间。仅有一个产品时不报区间。各组重叠，小分母和重复比较需谨慎。

正式命令已执行。`RUN_DIRS` 仅传 U1 的八个已登记绝对路径，G1 的四份路径由脚本固定。

```bash
source env.sh
mapfile -t RUN_DIRS < <("$LT_PY" -B - <<'LOCKED'
from lt.records import labels, read
from pathlib import Path
for job in read(Path('configs/u1.json'))['jobs']:
    print(labels(job['label'])[0])
LOCKED
)
OUT="$LT_ROOT/scores/paired-reference-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset --cpu-list 16-18 "$LT_PY" -B -m lt.paired_reference_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU 预检证据在 `$LT_ROOT/scores/paired-reference-check-20261227T231037Z-gpu41-96d0b86a-842f-40b8-8e24-9f66179bfbe9/`。预检纠正了 G1 的两条 64 档路径对调，按标签、配置和权重复核四份登记记录。首次重算分箱用嵌套列表直接索引触发异常，改为二维整型张量。16 档两个历史权重抽取同一批 8 件，参考分箱和待检原向量摘要均吻合，见 `g1-02.log`。五项合成测试通过，含八路真实算子的独立复算，见 `tests-01.log`。

## 正式重放和误报

2026-12-28 · local-measurement。第一次 CPU 核查在写表前因 `weights, template or host changed: m512` 退出。发现用同一个键锁住 16、64 两个预定待检数量。逐项比较锁字段，只有 k 随预算变化。现将 k 与固定配置单独匹配，仍逐权重锁其他全部字段。已加回归测试，预算互换、权重与参考数量漂移均拒绝。本文件所列命令在修正后通过。证据位于 `$LT_ROOT/scores/paired-reference-audit-20261228T001003Z-gpu41-12340de8-54a7-4eda-8e85-59a43e2a622a/`，`summary.json` SHA-256 `a2ec951c22f6a1bfb34a1d3e362b4bd2060aa01dc04df5df6990fe25bbdfbd51`。

- G1 的 wide 与 U1 的 ref_pool 两预算两种权重各 1,536 次同题重放。首词变化 0，候选分数最大差 0。384 件独立重建 8 种参考布局，match、ring 与高精度匹配分配的不同选择均为 0。每件 match 平均有 2.69 个首选冲突，最终 16 个参考视觉token 无重复，平均 5.21 个坐标与前 16 个待检视觉token 相同。ring 平均 11.96 个相同。
- map、待检 16 个视觉token，合并两组后，match 相对池化的正常误报 50 → 37 /96，新报 1，消除 14，差 −13.54 个百分点，按产品配对重抽 95% 区间 [−22.92, −4.17]。不可见误报 53 → 42 /96，新报 3，消除 14，差 −11.46 [−21.51, −1.94]。可见召回 165 → 163 /192，救 5 丢 7，差 −1.04 [−5.21, +3.13]。定位 55 → 56，救 6 丢 5，屏蔽无缺陷选项后 117 → 114，救 9 丢 12。两个分组及不同指标复用图像，未作多重检验修正。
