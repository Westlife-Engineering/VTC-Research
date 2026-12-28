# R3 · 同一张正常参考图拆成两槽会改变什么

2026-12-28 · Tier 3 · [配置](../configs/r3.json) · [实现](../lt/reference_format.py) · [审计](../lt/reference_format_audit.py) · [单测](../tests/test_reference_format_audit.py)

## 固定条件与四个对照

dev1、dev2 各 192 个工件，wide 与 Global 分开，A1-m512 与 E1-map 分开。每题待检图 64 个视觉token，独立正常参考始终只有 A 一张，共 16 个参考视觉token。R3 的 `support_view_ids=[A]`、`kr=[16]` 按物理图记录，`slot_kr` 按实际槽记录为 [16] 或 [8,8]。历史 AA8 把同一个 A 分别登记在两个槽，保留 [A,A] 和 [8,8]。

| family | 右减左 | 保持与改变 |
|---|---|---|
| pool | coarse − fine | 保持 4×4 锚点。16 个细分箱均值换为 8 个粗分箱均值，各自沿纵向覆盖两格 |
| order | tile − coarse | 取值多重集和锚点相同。改为把完整 2×4 序列重复两次 |
| anchors | repeat − tile | 有序张量相同。局部锚点改为随 2×4 序列重复 |
| split | 每种内容的两槽 − 一槽 | 原始有序张量和局部坐标不变，按前八、后八拆槽。文字、图像标记与全局位置同时变化 |

**workspace-inference**　若分槽前后差异明显，需要把文本与全局位置变化一起解释。四种内容的分槽效应可以不同。coarse 对 fine 同时改变池化范围和不同均值的数量，不能只归因于重复。以上对照均不增加独立参考信息。

## 审计范围

- 只接收已登记且成功退出的配置、证据与预测。锁定两组原始清单、模型和检查点、单图缓存的 [8,16,24] 层记录、原提示、四题 B4 顺序、选项及标签。读取缓存中已有的原向量，独立从 16×16 网格生成 4×4 或 2×4 分箱，FP32 求均值后转回 BF16。先重建完整有序张量，再逐槽核对来源、光栅坐标和实际摘要。`tensors.csv` 每个支持和内容记录重建的整张量摘要。
- 按实际槽数重新分词并逐题验证完整 M-RoPE 摘要和长度，包括 repeat 单槽内的重复坐标。每个待检路由与权重要求跨内容和槽数的待检原向量、坐标以及 map 额外输入和适配后摘要一致。基础 MLP 未单独记录适配后摘要。不同权重之间只核对原始待检输入。
- `replay.csv` 对两权重分别核验 fine 单槽与 R69-dev-1 的同一路由。repeat 双槽只对 m512 核验 R2-AA8。共六个历史对照，各四题。物理参考登记方法的差异单独处理，不容许题面、位置或实际有序输入漂移。若输入核验通过但首符号 ID 或候选 logits 改变，保留 `mismatch.csv` 并报错。仅凭候选差异不能诊断后端数值原因。
- `logits.csv` 按题列首符号变化数、候选分数变化数、绝对差、位置变化数及长度与待检起点改变量。`paired.csv` 给严格各题正确数、报警率和阳性去空选项后的象限首选。before/after、up/down 为件数，delta 为比例差。按产品整组配对重抽 2,000 次，报 95% 百分位区间。微小沿用可见且面积 × 400 小于 1024²。各组有重叠，未做多重比较校正。

## 复放

正式命令尚未执行（unverified）。`RUN_DIRS` 仅传八份已登记 R3 绝对路径。脚本固定三个历史 ID。

```bash
source env.sh
OUT="$LT_ROOT/scores/reference-format-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset --cpu-list 16-17 "$LT_PY" -B -m lt.reference_format_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```

local-measurement · gpu41 CPU 预检在 `$LT_ROOT/scores/reference-format-check-20261227T231813Z-gpu41-fc86fbf8-45c6-4090-b40a-fa48a06891b3/`。三份历史记录各抽查 8 件 × 2 路 × 4 题，身份、布局与预测通过，见 `history-01.log`。五项单测见 `tests-01.log`。冻结分词器与 384 件原题单的相同回答模拟见 `simulation.log`。拆槽使序列长度增加 10，待检图 M-RoPE 起点后移 26。该模拟只核对分词、分母和汇总逻辑。

## 正式复核

GPU41 R3 八个父 Run 全部通过。工件两组各 192 件。每个视角独立核对四种正常输入、每种两个槽制、两组权重与两条路由。9,216 条历史请求逐题重放的首选、候选分数及位置摘要一致，包括两种权重单槽 fine 及 A1 的重复双槽。单槽拆分后总长度增加 10，待检图位置编码起点增加 26。所用证据为 `$LT_ROOT/scores/reference-format-audit-20261227T233324Z-gpu41-636503c2-7c83-4f40-8797-98c5a85f5705/summary.json`，SHA-256 `12fcdfd3d54c4fed15509f8199540c01760666d9e248bc116a9a7fde49faf824`，含父 Run、代码和表摘要。
