# 正常参考干预的配对评分

[制题与隔离](REFERENCE.md) · [评分入口](../lt/reference_score.py) · [合成测试](../tests/test_reference_score.py) · [公共计分](../lt/score_compare.py)

范围为 gpu41 E001 的 dev1、dev2，各 192 件，每件单视角四问。每次只评其中一组，不跨组拼接。以下记录 CPU 核验协议和合成测试，正式预测的评分结果另按 Run 登记。训练与模型评估不在此脚本内。

## 输入与比较

令 A、B 为种子 42 的前两张正常参考，C、D 为种子 2027 的前两张。按每次请求计数。固定 A1-m512 末步，查询 64 个视觉token，四条公共路由为 wide、global、lf、ub。已有 A、AB8 中的 r69-1s、r69-2s 校验身份及布局后排除。接收八个成功的父 Run，顺序任意，模式按配置识别。

| 比较标识 | 对应面板后缀 | 槽位 | 参考视觉token | 总视觉token | 独立参考数 |
| --- | --- | --- | --- | ---: | ---: |
| A | 原版 | 0 | 16 | 80 | 1 |
| B | _refswap | 0 | 16 | 80 | 1 |
| AB8 | 原版 | 0,1 | 8,8 | 80 | 2 |
| BA8 | _refswap | 0,1 | 8,8 | 80 | 2 |
| AA8 | 原版 | 0,0 | 8,8 | 80 | 1 |
| AB16 | 原版 | 0,1 | 16,16 | 96 | 2 |
| C | _ref2027 | 0 | 16 | 80 | 1 |
| CD8 | _ref2027 | 0,1 | 8,8 | 80 | 2 |

公共表中的 `adapter`、`base_adapter` 用上表标识不同输入，实际预测的适配器始终为 `m512`。AA8 只作格式诊断，单列 `format_diagnostic=True`，`shot=1`。先校验原清单中两个不同的候选，再针对 AA8 单独要求两个槽位的视角 ID、池化特征及锚点都来自首图。重复图不送入常规双参考预测读取器。

- 同一路由上，A→B、A→C、AB8→CD8 检查换一张、换种子。先报全分母，再报 A≠C 的 176 件和两组参考全异的 136 件（dev1）或 139 件（dev2）。不择优。
- A→AB8、B→BA8、B→AB8、C→CD8 考察加入另一张。AB8→BA8 考察次序。A→AA8 反映重复首图、池化分辨率和多槽格式的合并影响。AA8→AB8 保持双槽格式，第二张的变化可能同时改变查询选点。
- A→AB16 与 AB8→AB16 单列更高预算。`same_budget` 比较逐槽向量，`same_total_visual` 比较总数。相同总视觉token 数下，图像标记和实际输入长度也会变化。单张 16 用 4×4 池化，8 用 2×4。视觉编码或路由成本并未由这些计数衡量。

## 验证和读表

1. 核对六份清单锁、两组预测分片与合并流的字节顺序、源码快照、请求配置、退出状态、计数、初始检查点和加载权重摘要。若已有 `evidence.json`，逐项比对证据大小与 SHA-256。指定开发组的母题、目标、选项和全部查询身份必须逐项相同。未指定开发组只查整文件锁、总数、布局编号和路由顺序，不在本次计算分数。
2. 按工件、路由、字段顺序逐问核对题 ID、支持顺序、首个 token 解码、有限选项分数、模板摘要和实际开销。在 CPU 上以已锁定的 448 缓存核验每槽 BF16 特征摘要，独立重建输入长度及 M-RoPE。核对的是记录的查询选点与其对应的适配前特征，未从头执行视觉编码、路由选点或模型前向。
3. 先看 `layout.csv`。同件查询选点的相同件数、交集和 Jaccard 可区分参考变化和查询布局变化。AB8→AB16 全路由、A→AA8 及 AB8→BA8 的 wide/global 如有选点差异会标 `investigate_drift`。此时需追查后才能解释干预。另看 `same_first.csv` 的 A=C 16 件，列出跨 Run 的选点、首个预测、选项向量差异和最大绝对分数差。这些是诊断，未按预测过滤工件。
4. `arm.csv` 为各臂，`paired.csv` 为后者减前者及区间，`transitions.csv` 为逐状态变化。前缀 `first_changed_`、`both_disjoint_` 给出相应子集。分别看 first 实际首个回答和 constrained 限选项结果。报告各题与联合命中、可见及微小召回、正常和不可见误报、非法输出、去掉无缺陷后的具体项排序、属性正确与报警的交集，以及可见性 Yes−No 对三种阴性集合的 AUROC。微小沿用可见且掩码面积乘 400 小于 1024²。
5. 固定每个统计量的有效工件集合，以工件为单位等概率有放回配对重抽 2,000 次，报告 95% 百分位区间。AUROC 并列按半分，跳过单一类别的重抽。`rescued`、`lost`、`retained` 分别是错转对、对转错、均对的件数，仅适用于命中类指标。误报看 alarm 的 up 和 down，排序均值越低越好。共用正常参考可能造成产品内相关性，区间为给定参考组的探索性读数，未校正多重比较。

## 重放与边界

依赖 E001 现有环境、NumPy、tokenizers、CPU torch、原 tokenizer.json 和 `cache/vision-448` 的 taps 8、16、24 缓存。正式入口如下（unverified，环境变量分别指八个父 Run 与一个新输出目录）。第二组须换输出目录并改为 `--dev dev2`。可由 `lt.records` 的 reference 分支登记，`summary.json` 包含来源、每臂开销、冲突数、分母和相对输出路径摘要。

```bash
source env.sh
timeout 1500 taskset -c 8-13 "$LT_PY" -B -m lt.reference_score \
  --runs "$A" "$B" "$AB8" "$BA8" "$AA8" "$AB16" "$C" "$CD8" \
  --dev dev1 --out "$OUT" --bootstrap 2000 --seed 20261228
```

gpu41 CPU 合成测试（local-measurement），工作树基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加未提交增量。评分器 SHA-256 为 `5792375bef8d3708f3c2774d2816ddbf3d6ac50582c4f9ca741f4dc5d954eecb`。以下命令在 E001 内执行，最终七项通过，日志为 `$LT_ROOT/scores/reference-score-tests/20261227T223438Z.log`。覆盖八种配置、双槽坐标手算、池化和选点、重复图与错误身份、清单关联、漂移标记及 32 臂模拟 dev2 闭环。仅为实现者自查，尚未验证正式 Run 上的质量。

```bash
source env.sh
timeout 300 taskset -c 8-13 "$LT_PY" -B -m unittest discover -s tests -p test_reference_score.py -v
```

## 运行时修订

2026-12-28 · R2 第一组已经在原版冻结快照评分。定位到逐题调用固定 tokenizer 的 `get_vocab_size()` 会重复求词表大小。仅将不可变大小移至审计开始处计算一次，继续逐题核对首个回答 ID、解码和选项分数。修订版 `lt/reference_score.py` SHA-256 `e10a82d6ef7783ad568f5e009cdd6d41ef3159dcbb89c386bd02859f6ac1094a`。同组 7 个测试通过，日志 `$LT_ROOT/logs/ref-opt-tests1.log`。两份代码的正式实图等价性另验，不能由合成测试代替。

## 正式双组核验

R2 [组一](../results/runs/20261227T230741Z-gpu41-75304f18bb354aa08d46a4b22053f114.json)与[组二](../results/runs/20261227T232335Z-gpu41-0ee9ab09510745e3abd211a605511d57.json)各 192 件、32 臂四问。两组 `investigate_drift` 均为 0。两种种子都给出同一首张参考图的工件，各组 16 件；每组四路各 64 次请求，选点、首选和候选分数全部一致。用修订版对第一组[重放](../results/runs/20261227T231441Z-gpu41-4aae12312ba14380bd7177cfeb5e43c2.json)，两次 11 份 CSV 的 SHA-256 全部相同。由 CPU 的 `exit.json` 得总墙钟 953.33、25.16 秒，仅作本次评分耗时记录，不是宿主模型时延。
