# E002 自动题的同图类型与位置正确率

每张合格图用同一选择器、预算、种子和视觉路径分别回答缺陷类型及绝对象限。两题都对计 1，另列仅类型对、仅位置对、仅一题对和两题全错。正常图的两题都使用各自题单里的无可见缺陷选项。此项是 [E002 §3.1](PLAN.md) 的自动题辅助诊断。[共用协议 §1](../MLLM-EVALUATION.md) 的缺陷题与人工结构题联合主指标、人工结构及关系题仍缺真值。绝对象限成绩无法衡量相对部件关系。

## 对比与分母

- 按 [Effects](EFFECTS.md) 的冻结对比，分列 Uniform、VisionSelector、S0 及保留 1/3、1/8。Full、原短集、匹配臂和干预臂在同图内配对。四臂交互为 `both − d − c + neither`，对应表保留同一视角集的四臂均对率。背景 Full 删行也对原短集给出参照。
- 可见异常和匹配正常图分列，按相机配对异常的冻结面积层列出全体、微小和较大。全体行可读各类别的均对率和同图净差。适用时另报各选择器的同视角交集，以及可见与正常两侧均适用的配对交集。
- `coverage.jsonl` 按选择器、预算、干预和切片给出冻结分母、实际读取数、类型与位置缺题数、两题都有真值的图量、干预合格数和缺测原因。无位置真值的图不进联合分母。已经出题但无效作答计错。已出题但缺整条初次读出的视角在相应对比计缺测。
- 剂量按交换上限 `M`、实际参照数和占原 K 比例列，最低剂量标出是否真零。变长背景按 `N−m` 或 `K+m` 各自分层。若同一视角在三个种子的该比较范围变化，仅进覆盖汇总。
- 每个种子先在图上判联合对错和跨臂转移，再取 42、43、44 的均值。转移数以等效视角计，可有小数。`transitions.both_wrong` 表示两臂均未达到联合正确。`arms` 的 `both_wrong` 表示某臂两题全错。保留率分母为参照臂联合正确，挽回率分母为参照臂联合错误。联合均对率净差及四臂交互给逐项 95% 区间，按类别重抽实物 2,000 次，随机种子为 42。净差以比例记录，乘 100 得百分点。各类别均只有一件实物时区间留空。
- `first` 使用初次严格读出。去首尾空白后仅接受合法单个大写字母，缺答、复合串和超长均计错。`stable` 使用两题各臂与各种子均通过已有重放核验的视角。若两份样本完全相同，`stable` 为 `null`，实际敏感性样本数见 `sensitivity_n`。初次估计保留被重放筛除的图。

输出包含压缩汇总 `contrasts.jsonl.gz`、覆盖表 `coverage.jsonl`、汇总及文件摘要 `summary.json`、收据指纹 `evidence.json`。逐题答案、选格和图标识留在原始收据。CPU 入口使用 [receipts](diagnostics/receipts.py) 全量复验 E002 收据、题单、初次和重放读出，开发侧另复核 E001 同题原短集与 Full。可提供原 [Effects](EFFECTS.md) 的 `evidence.json` 及已登记的 SHA-256，对照本次完整重验所得的作业、E001 原始收据和比较计数。终端打印当前 `evidence.json` 的 SHA-256。

## 运行

从 E002 目录启动 CPU 检查。下列命令只使用既有 8 图 Uniform 开发先导。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
joint_dir=$(mktemp -d "$IVT_RUNS/tmp/e002-auto-joint-XXXXXX")
taskset -c 99-101 "$PY" -B -m diagnostics.auto_joint \
  --runs "$IVT_RUNS/E002/analysis/pilot-u.runs" \
  --e001-runs "$IVT_RUNS/E001/scoring/quick-v1-runs.txt" \
  --scope quick --selectors uniform \
  --calibration-sha256 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146 \
  --receipts-evidence "$IVT_RUNS/E002/analysis/u-proof-v3/evidence.json" \
  --receipts-evidence-sha256 e3600b55a6d79d13660ab3c72d2317cc2c0290e66a2501a26d44a606295d3c55 \
  --output "$joint_dir/auto-joint"
taskset -c 99-101 "$PY" -B -m unittest discover -s tests -p 'test_auto_joint.py' -v
```

正式开发分析使用 `--scope all`、全量设计作业清单和 E001 全量原题作业清单，`--selectors` 用锁定顺序。含 S0 时传 `--final-sha256` 指向共同停止决策的已登记 SHA-256。若传原 Effects 收据，使用同批完整设计收据及其摘要。本次命令仅以 Uniform 快检验证。

复核入口使用 `--scope all --panel "$review_root" --panel-sha256 "$review_sha" --prelock-sha256 "$prelock_sha"` 和复核作业清单，省去 `--e001-runs`。选择器及 S0 终点仍按 [REVIEW.md](REVIEW.md) 的预锁定证据。复核解释遵循预登记的假设、方向和判据。本次对复核调用路径做了静态和合成检查，真实复核组未读取。

## 开发先导验算

`local-measurement`　固定 8 个不同实物视角，可见和正常各 4，四个品类各 1 对。每图有两个自动题真值。以原始生成串独立复算两档及所有适用干预，核对 1,490 条对比、156 条覆盖汇总和输出摘要。下表只反映流程。

| Uniform 预算 | 视角类型 | 合格图数 | Full 两题全对图数 | 原短集两题全对图数 | 错转对 | 对转错 | 稳定视角 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/3 | 可见 | 4 | 0 | 0 | 0 | 0 | 4 |
| 1/3 | 正常 | 4 | 3 | 2 | 0 | 1 | 4 |
| 1/8 | 可见 | 4 | 0 | 0 | 0 | 0 | 4 |
| 1/8 | 正常 | 4 | 3 | 3 | 0 | 0 | 4 |

以上各项的配对区间留空。执行端路径为 `$IVT_RUNS/tmp/e002-auto-joint-8bEF3R/auto-joint`，`evidence.json` SHA-256 为 `608878c6684983ff30420349f901707ad622d8cccd6302ea049eaca6807b2511`。正式开发和封存复核的联合汇总尚待对应作业收据。
