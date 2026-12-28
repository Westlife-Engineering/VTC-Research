# U2 · 匹配的参考内容与参考坐标

2026-12-28 · Tier 3 · [配置](../configs/u2.json) · [算子](../lt/support_cross.py) · [独立核验](../lt/support_cross_audit.py) · [测试](../tests/test_support_cross_audit.py)

## 四臂对照（workspace-inference）

固定 E1-map、B1、同一首张正常参考。每题在语言模型入口各保留待检及参考视觉token 16 个。只评可见性。第一个字母表示向量，第二个表示 M-RoPE 坐标。G 是每个 4×4 分箱内偏移 (2,2) 的固定格，M 是按待检偏离顺序无重复匹配后重排成光栅序的参考格。

| 向量与坐标 | 路由 | 固定另一个因素后的对照 |
| --- | --- | --- |
| GG | `ref_grid` | 固定网格基准 |
| MG | `cross_match_grid` | `value_grid` = MG − GG |
| GM | `cross_grid_match` | `coord_grid` = GM − GG |
| MM | `ref_match` | `value_match` = MM − GM，`coord_match` = MM − MG |

`interaction` = MM − MG − GM + GG。先看两种固定坐标下换向量的方向是否一致，再看固定向量换坐标。两种方向应和各自误报、召回及分差一起解释。若原始误报变化在校准后消失，且排序、同题换图分差未改善，结果符合整体报警倾向移动。若只在 MM 改善，应检查内容与坐标的交互及任意错配的破坏。匹配向量携带原图空间上下文，集合和因果读取顺序会同时变化。`cross_match_shuffle` 在 MM 坐标上将向量循环平移 8 位，同时改变内容与坐标的配对和读取次序，单独比较不能隔离其一。不同图像使用相同的物理参考，M 选择的视觉token 仍可能随图像改变。

## 复核口径

- 八个成功作业均须已登记。检查归档摘要、代码、权重、清单、请求、选项、首符号、冗余分表及每题完整 M-RoPE。调度器按键序序列化 `manifests`，工作进程据此读取，以实际顺序核对。跨提示和路由锁定待检原索引、来源、原值、map 额外输入及适配输出的摘要。相同视角与提示在 B1 重复出现时要求首符号和 logits 一致。
- `inputs.csv` 每件一次，共开发 384 件与独立正常校准 480 件。用缓存重建待检原值和八路参考来源、坐标及特征哈希。按 [U1](PAIRED-REFERENCE-AUDIT.md) 口径，从已锁的 wide 分数次序独立复算 match、ring 的 FP64 供体选择，最优差容限 5×10⁻⁶。map 附加输入与适配后输出按记录比对，未在 CPU 重新运行适配器。五个共享路由逐件复查两个 U1 父作业的布局、待检与参考摘要及位置。B4→B1 改变推理批次，首符号及候选分数差异单列在 `summary.json` 的 `history`。
- `effects.csv` 分 dev1、dev2 和 pooled。每个 `effect` 是单臂值、命名差值或交互，`match_*` 均以 MM 减后缀指向的臂。比例为 0 到 1 量纲，`count` 为单臂事件数，`up/down` 为成对差值中新增和消失的事件数。误报的增加与召回的增加含义相反。产品整组配对重抽，报告 95% 百分位区间，校准集及阈值固定，未计校准抽样不确定性或重复检验。
- `actual_yes` 用原序与换序各自真实首符号。按语义映射 Yes−No 分差，`mean` 为同图两序分差均值。`zero` 用严格大于零，首符号并列时可能不一致。`cutoffs.csv` 沿用 [control_score](../lt/control_score.py) 对各臂、各顺序及均值单独定标。5%、10% 分别取校准分差第 456、432 小值，严格超过才报警。报告实际校准误报和开发集误报、可见及微小召回。微小条件为阳性掩码面积 × 400 小于 1024²。
- AUROC 的 `subset` 标负例来源，`both` 合并正常与不可见，正例均为可见。另按同产品、机位、支持和题面的直接配对计算阳性减阴性 `margin_gap`、排序胜率 `rank`，两处排序并列计半分。`both_ok` 是单序双图均答对，`four_ok` 要求两序双图均答对。86 对重复使用开发图像，不能加回总样本数。

## 重放

gpu41 CPU 预检（local-measurement）。下列测试共九项通过。自检用 U1 两个已登记父作业读取五路各 384 件历史记录，另将 dev1 前两件的历史布局与缓存上重建的三路交叉输入一同核验。双序统计用合成数据检查。预检未读取 U2 预测，正式结果待登记后运行（unverified）。

```bash
source env.sh
timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_support_cross*.py' -v
mapfile -t RUN_DIRS < <("$LT_PY" -B - <<'LOCKED'
from lt.records import labels, read
from pathlib import Path
for job in read(Path("configs/u2.json"))["jobs"]:
    print(labels(job["label"])[0])
LOCKED
)
OUT="$LT_ROOT/scores/support-cross-audit-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.support_cross_audit \
  --runs "${RUN_DIRS[@]}" --out "$OUT" --bootstrap 2000 --seed 20261228
```
