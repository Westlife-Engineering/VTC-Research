# E002 · Real-IAD 封存复核题单

按 [E002 计划 §1–3](PLAN.md) 和[共用协议 §2](../MLLM-EVALUATION.md)预先登记可用选择器、问题、效应方向、子组和判据。设计组、S0 选模和报警校准的证据摘要随预锁定文件固定。先在 CPU 合成数据上验证取样，再按封存清单执行真实复核。下文保留预锁定和开封的先后记录，实测见文末和[报告](REPORT.md)。

## 预锁定

在 E002 目录准备 `review-spec.json`。文件路径可相对于规格文件所在目录。摘要取自已登记的源证据。以下路径及字段值是模板，运行前填入实际文件、摘要、选择器和设计组确定的完整判据。

```json
{
  "data_lock": {"path": "/run/E003/real-s0/data/lock.json", "sha256": "<data-lock-sha256>"},
  "artifacts": {
    "design": {"path": "/run/E002/real-design/summary.json", "sha256": "<design-summary-sha256>"},
    "selection": {"path": "/run/E002/analysis/design/evidence.json", "sha256": "<design-evidence-sha256>"},
    "matchcheck": {"path": "/run/E002/analysis/design-tight-v2/evidence.json", "sha256": "<matching-evidence-sha256>"},
    "power": {"path": "/run/E002/analysis/design-power/evidence.json", "sha256": "<power-evidence-sha256>"},
    "timing_source": {"path": "/run/E001/scoring/wall-planning/summary.json", "sha256": "<design-timing-sha256>"},
    "timing_power": {"path": "/run/E001/scoring/time-power-v2/summary.json", "sha256": "<timing-power-sha256>"},
    "training": {"path": "/run/E003/real-s0/formal/final.json", "sha256": "<training-final-sha256>"},
    "calibration": {"path": "/run/E002/calibration.json", "sha256": "<calibration-sha256>"},
    "criteria": {"path": "/src/E002-defect-context/review_hypotheses.json", "sha256": "<criteria-sha256>"},
    "decision_program": {"path": "/src/E002-defect-context/diagnostics/primary_summary.py", "sha256": "<code-sha256>"},
    "primary_summary": {"path": "/run/E002/analysis/design-maincheck-v2/summary.json", "sha256": "<deletion-and-background-sha256>"},
    "joint_planning": {"path": "/run/E002/analysis/design-primary-power.json", "sha256": "<planning-sha256>"}
  },
  "selectors": ["uniform", "visionselector", "s0"],
  "hypotheses": [
    {
      "id": "<stable-id>",
      "contrast": "<intervention, matched comparator, metric and budget>",
      "direction": "<expected direction>",
      "subgroups": ["<prespecified applicability and subgroup definitions>"],
      "criterion": "<effect, interval, denominator, and decisions for sparse or missing evidence>"
    }
  ]
}
```

设计组的严格匹配和自动题[功效模拟](POWER.md)须分别完整复算。预锁定程序在读复核清单前，检查两者与主效果使用相同作业、全部视角和阈值，并比对三份分析的源码摘要和每个原表的长度及 SHA-256。[E001 时延模拟](../E001-lightweight-routing/LATENCY-POWER.md)使用 `timescore` 的设计组末位投影自然生成摘要，须包含 16 个候选预算组合、每个组合四片双向的完整配对，以及 Full 和候选各自的 launcher 退出收据摘要。程序逐行检查 `planning.csv` 的 448 个情景、类别配额和按源分位数得到的缩放值。同一批验证在取样和每次复核作业前重新运行。每类至多 4 对的机制复核与设计组等额，用于检查在相同规模上能否重现方向。正式验收另行定容。若设计功效不足，按原门槛给出未确定并保留实际可比范围。

`artifacts` 可补入冻结选模和检查点登记文件。`selectors` 按 `uniform`、`visionselector`、`s0` 的相对顺序列出实际可运行的方法。所有已登记的方法均使用 1/3 和 1/8 两档。`prelock` 验证数据锁及每份证据文件的摘要，绑定题单和干预源码摘要，并发布 `prelock.json`。在揭封前将打印的 `prelock_sha256` 登记到独立运行记录。

独立审查发现，原消费者写死三方法而登记接口允许按资源缺项。现改为干预与 Full 控制共用完整锁校验，严格照已登记的清单和顺序执行，仅当含 S0 时强制核验 `training` 中的共同终点。预登记代码摘要另覆盖 `analysis.py` 和 `ivt/estimates.py`，防止重放与重抽定义在揭封后变更。本次三路均纳入设计，必须等待逐格头最终锁定，不能为提前揭封而删去 S0。

原来的文件摘要校验也无法排除用 8 张先导替代完整设计组的情况。`prelock` 和 `sample` 现在均在读封存目录前检查 `selection`。它必须是 [收据复算](diagnostics/receipts.py) 按 `--analysis effects --scope all` 输出的 `evidence.json`，与同目录分析摘要、训练共同终点重载结果、设计组数据锁、题数、逐臂 E001 比对数及校准一致。正常组和可见缺陷组共 192 件 566 题，缺题位置不补。逐题输出和提取后的源图留在执行端。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1

REVIEW_PRELOCK="$IVT_RUNS/E002/review-prelock.json"
REVIEW_ROOT="$IVT_RUNS/E002/real-review"
taskset -c 97-99 "$PY" -B -m diagnostics.review prelock \
  --spec "$REVIEW_SPEC" --output "$REVIEW_PRELOCK"
```

## 一次性揭封与输出

`sample` 先用独立登记的 `REVIEW_PRELOCK_SHA` 核验预锁定文件、原证据和源码，再读取由 [E003 数据锁](../E003-real-iad-scorer/DATA.md)绑定的 `catalog.jsonl`。扫描源字节以验证整个目录摘要，反序列化与配对限于 `confirmation`。从 E003 数据锁取得 24 个训练品类。固定种子 42，同品类同机位匹配一个可见缺陷和一个正常视角，整组物理件去重，排除同时含正常和异常实物的连通组。每类最多四对。先保留可达到的配对数，再优先覆盖机位和缺陷面积层，同优先级按固定哈希选取。目标和上限均为 96 对，缺额按类别保留。原始 ZIP 只提取入选视角的 JPEG 与相应 PNG，并逐件核验原文件和 RGB 摘要。

```bash
taskset -c 97-99 "$PY" -B -m diagnostics.review sample \
  --prelock "$REVIEW_PRELOCK" --prelock-sha256 "$REVIEW_PRELOCK_SHA" \
  --output "$REVIEW_ROOT"
```

CLI 打印 `summary_sha256`、实际二类图量和配对缺额。将 `summary_sha256` 作为 `Panel(REVIEW_ROOT, review_sha)` 的第二参数和 `editplan.build(..., review_sha=review_sha)` 的关键字参数。用 `scope=all` 按对分片，按实际配对数选择分片数。无配对时只记录缺额。`summary.json` 登记 `role=sealed-review`、原角色、预锁定摘要、各类实际分母、机位与面积层分布、题型和控制缺口、输入和输出摘要。锁 `summary.json` 时连带锁定随目录保存的预锁定文件。下游接口沿用 [设计题单](QUESTIONS.md#运行和接口) 的 `design_images.jsonl`、`design_pairs.jsonl`、题目与控制文件命名，视角行的 `role` 为 `sealed-review`。本组只发布完整复核批次及自动题材料。

原图、掩码和标签保留在独立运行目录。推理请求保持设计组的输入白名单，只有题号、题型、提示和匿名图路径，控制请求另含控制变体。类型代码冲突、60% 象限判据未达到、换图真值缺口和结构真值缺项按原题单规则登记。分母以冻结后的实际合格图和配对为准。

## 2026-12-21 判据与复算

[六项判据](review_hypotheses.json)在看过开发先导四对、E001 自动题和 S0 验证结果之后、192 件干预汇总和封存复核取样之前指定。先导属于设计组，随全组只计一次。设计组仍有探索性。唯一主要方向是删除已选缺陷格 D 对可见图严格定位的影响。依次按 VisionSelector 192、72 及逐格 S0 192、72 报告四格。两批分别判定四格合取，跨批要求两批都通过同一方向。每批各格合格实物可以不同。单格 95% 区间是边际区间，不能解读为八个同时覆盖的置信区间。其他方向用于解释，不以最有利的算子替补主对比。

`hypotheses` 直接取判据 JSON 内容，`criteria` 另绑定该文件原字节。预锁定还绑定主汇总程序、设计组主汇总及[四格规划](POWER.md#四格共同抽样)。`power_primary.py` 随所有 `power*.py` 一起校验。时延定容输入取事先约定的 16 个末位投影目标，不纳入随后完成的投影、缩图和分段诊断。主计时结束要逐对回核定容样本。

从 E002 目录复算，`effects_sha` 和 `match_sha` 分别取登记的效果与较严匹配 `evidence.json` 摘要。复核批替换相应两个输入及输出名，不复估功效。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
p="$IVT_RUNS/E002/analysis"
taskset -c 108-110 "$PY" -B -m diagnostics.primary_summary \
  --effects "$p/design" --sha256 "$effects_sha" \
  --match "$p/design-tight-v2" --match-sha256 "$match_sha" \
  --output "$p/design-maincheck-v2"
```

`primary` 给出视角数、三种子编辑资格、缺题、可比数、稳定数、三种子平均的改对和改错数、主区间、稳定及较严匹配点值。改对和改错可为三分之一的倍数。效应为目标减匹配，原始单位 0–1。`primary-classes` 显示零、一和多件的来源，`primary-matching` 按实际交换量和其余编辑范围给出残差。`background-coverage` 列全 3 × 2 × 2 × 2 格，无共同对比、无完整读出和无稳定读出分别登记。定长合并行不再累加进各精确范围。`background-groups` 按同家族、起点、K、题型、实际范围、阶段对接两批，跨批取键的并集，缺行按缺测。初答与稳定完全相同时共用初答行，稳定数为零时不推断。分层范围未在两批同时出现时不判断重复。

独立复核发现，最初实现把未清点的缺真值填成零，且有编辑资格但全缺该题时可能报错。现按名册核对编辑覆盖，再从编辑数减有题数得到缺口，与较严匹配记录交叉核对。原通用导出未核算的缺真值留空。合成夹具复查有 1 件可编辑、1 件缺定位真值和 0 件可比，结果不填零效应。三起点先导用 `design-quick`（`9231ab17e0b70bb03be819fa4939deb65e5da0f91f675d7d09e7dd05d43ec918`）和 `quick3-match`（`5076e04be1e01bd9e631a978c6dd502bd5b2d19c5a385b4eaee6db8b3e6aaf79`）复算，`quick3-maincheck-v4/summary.json` 为 `d2491e9eeb5ac429af31e4c1a2fd90af8923df74093d87fad0523bbec8353197`。覆盖四对，名册冻结共 96 对，先导四格均无可判区间。

设计组 Full 控制来自 E001 的三变体严格读出，复核组来自 [E002 Full 对照](CONTROLS.md)。换图原目标与新目标须可区分，重排只看原答对且正确字母已换位的可见题。任一规定分母为零记缺测。其余换图和重排只给计数筛查，并列无效数。所有比较仅涉及现有自动题。

### 预锁文件与内容核对

独立检查发现，仅绑定新增文件的 SHA-256 仍可能把先导主表或不一致的判据同时锁入。现在三选择器清单要求四项补充材料齐备。程序在接触复核名册前比对判据全文和六项顺序、主判读代码、设计组两处收据、联合规划的设计清单和功效来源，核查全组标记、两份实物配额、具名四列、每列的可比总数与各品类可比数。主表各分卷均须通过长度与摘要复核。该核对保证记录来源及合格计数一致。实物级对应另由同源作业、冻结题单和逐题收据校验。缺项、替换先导、判据漂移、类别数不合及改表的失败测试见 [test_review_primary.py](tests/test_review_primary.py)。

### 揭封前的附加核对

独立复核发现，原预锁覆盖了判据和主汇总，跨批汇总、分批导出、剂量汇总和画图入口仍可更换。现将 `decision_tables.py`、`panel_release.py`、`dose_summary.py`、`panel_figures.py` 的字节摘要一并加入预锁，在取样、推理和跨批判读入口核验。主判据、分组与阈值未改。去重对照另需核验独立的原作业收据，详见[冻结前回归](PANEL-TABLES.md#冻结前回归)。[背景案例](BACKGROUND-CASES.md)按固定哈希抽取，仅作设计组解释。

## 2026-12-21 揭封前登记

北京时间 08:16，gpu41 独立工作树 `codex/efficient-industrial-vtc-gpu41`，输入与分析代码见提交 `53c76cc6909b46a97351257fb390f4891cb3371c`。复核样本尚未提取。已用上述规程完成实际锁定。实测主结果、估计和判据分开登记。

- [预锁原件](results/review-lock/prelock.json) SHA-256 `9848cbaf2798d15b127c9b45c99a9883f63ac2bb85f8a534ca2522e8043b2e3c`。gpu41 路径 `$IVT_RUNS/E002/review-prelock.json`。由[规格](results/review-lock/review-spec.json)（SHA-256 `e009ce32a9f8f9fb0b10ae3ee1970182f5977d1116e0fc4f014993a7f786f4dc`）在 CPU 89–91 生成。引用 1 项数据锁与 12 项独立来源。取样前从 GitHub 远端分支重新核对该文件的字节摘要，GPU 执行继续核验全部引用。
- [方向与判据](review_hypotheses.json) SHA-256 `d09197bdcad5f8e92cad21d4333b98abd515a636f4910884da25897d2e5d40b1`。起点为 Uniform、VisionSelector、第 4 轮逐格 S0。两档分别保留 192 和 72 行。设计、复核分别报告，同一学习起点的一档和另一档不合并。控制组、稳定性、匹配残差、未标结构均按原规则处理。
- 复算的 GPU 作业清单为 `$IVT_RUNS/E002/analysis/design.runs`，SHA-256 `09943212b16eb7f215ddf4bddb2bb12774fb154cd07dee32645c3e2f86297cce`。对应 [47 份运行记录](results/runs/)和[主效果收据](results/receipts/design/evidence.json)。按 `jobs[].run_id` 顺序逐行写入，末尾保留换行。独立[较严匹配](results/receipts/design-tight-v2/evidence.json)、[定容](results/receipts/design-power/evidence.json)和[去重](results/receipts/design-disjoint/evidence.json)使用相同原始作业。较严匹配全缺真值的修订见[前后核对](MATCHCHECK.md#全设计组缺题修正与独立回读)。

`local-measurement`　原始 [design-maincheck-v2 主表](results/design-primary/primary-01.csv)在 96 件可见实物上，VisionSelector 两档有 78、63 件可比，逐格 S0 两档有 86、78 件可比。缺陷格移除减去等量匹配普通格移除的严格象限准确率差依次为 −19.66、−20.63、−19.38、−7.26 个百分点。四个配对区间均低于零。较严匹配可比分母为 0、0、0、2。后者没有足够数据判读，主表也无法识别位置等残余混杂。[五张原表摘要](results/design-primary/summary.json) · [按类分母](results/design-primary/primary-classes-01.csv) · [匹配残差](results/design-primary/primary-matching-01.csv)

`estimate`　若每个学习起点和预算的真实定位准确率均下降 5 个百分点，按本次设计组的经验分布模拟，每类 4 件可见时，单批四个区间都支持方向的频率为 9.0%（模拟误差区间 6.1%–13.1%）。每类 32 件为 81.6%（76.4%–85.9%）。该假设下当前规模对小效应把握不足。保持已有的每类最多 4 对封存复核安排，按实物独立检验同规模的方向，保留缺项和未确定。扩样曲线复用了有限实物，不能定出正式验收规模。[联合模拟](results/review-lock/design-primary-power.json) · [E001 时延先决材料](../E001-lightweight-routing/LATENCY-POWER.md) · [绘图入口](PLANNING-FIGURE.md)

![四个主定位比较在给定效应下的单批支持频率与按类候选实物数。](results/review-lock/e002-primary-planning.png)

## 复核名册与实物隔离

`local-measurement`　北京时间 08:21，从 GitHub 读回 `f4677bba1064a4820370a8375d83842402d67054` 和[预锁文件](results/review-lock/prelock.json)，核对来源及 SHA-256，在 gpu41 执行一次 `sample`（CPU 89–91）。[复核名册摘要](results/review-roster/summary.json) SHA-256 为 `9dbe8317b4b1eea71c4d199a172cf20119df60de2c16a4d44a6dbe315c94d0ad`，原件在 `$IVT_RUNS/E002/real-review/summary.json`。24 个训练品类每类可见、正常各 4 件，共 96 对，缺额 0。二元 192 题、类型 192 题、象限 182 题，另有 10 件无唯一象限真值。纯文本 566 题、换图 556 题、重排 374 题，合计 1,496 个对照请求。换图少 10 题的原因是配对另一侧没有定位真值。

[实物隔离复算](check_rosters.py)按实际训练和验证缓存清单、原材料目录及三套评估清单逐项交叉核对。复核组与 4,096 个训练视角、512 个验证视角、240 张正常校准图和 192 张设计图的视角 ID、实物连通组、实物 ID、源文件 SHA-256、解码 RGB SHA-256 交集全为空。训练品类相同。验证与设计间已知的一个正常实物重合是不同视角，设计组另报去掉整对后的读数。复核图像逐张解码核验；48 个分片各含两对、不拆分配对。结果见[重叠计数](results/review-roster/review-rosters-v2.json)，SHA-256 为 `cd61f576230a844a8b40994be362339887c5c1e532849080b9fc7059ca39c504`。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
CUDA_VISIBLE_DEVICES='' taskset -c 93-94 "$PY" -B check_rosters.py \
    --review 9dbe8317b4b1eea71c4d199a172cf20119df60de2c16a4d44a6dbe315c94d0ad \
    --prelock 9848cbaf2798d15b127c9b45c99a9883f63ac2bb85f8a534ca2522e8043b2e3c \
    --calibration 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146 \
    | cmp - results/review-roster/review-rosters-v2.json
```

## 2026-12-21 复核收据

`local-measurement` · gpu41 的 48 个分片覆盖 96 对实物，另有一份 [Full 对照运行记录](results/runs/20261221T105612Z-gpu41-0bcc4ab6e3e348e89b36f9e6f65bb7e7.json)。49 份均正常退出，未记录 GPU 冲突。每份的启动命令、Git 版本和产物定位见[运行登记](results/runs.jsonl)。冻结的 61 个程序文件逐一复核通过。切换作业时分支上新增的其他结果不影响这些程序的摘要。

| 范围 | 实际覆盖 | 资源口径 |
| --- | --- | --- |
| 三种选择器和 Full，所有适用干预 | 566 题产生 180,130 次初答。32,625 条规定重放的路径各重复三次，97,875 次齐备，无不稳定路径。另有 1,344 次不复用缓存的校验 | 按 48 份运行时长求和约 9.204 GPU·h，单份峰值最大 17.558 GiB |
| Full 题面对照 | 纯文本 566、配对换图 556、重排选项 374 | 单独约 0.158 GPU·h |

同一张图、多次重放和图捕获均不增加独立实物数。执行路径中 276,277 次图调用和 1,728 次预热覆盖初答与重放。另核对 864 个分片内 eager 布局。这里的用时含诊断开销，不进入 E001 加速表。

下列文件位于 `$IVT_RUNS/E002/analysis/`。前两份名单可从[干预收据](results/receipts/review/evidence.json)的 `jobs[].run_id` 顺序和上面单一对照的文件名还原，按行记录，保留末尾换行。

| 文件 | SHA-256 |
| --- | --- |
| `review.runs` | `27a01330586f26ceb12158f2abdb84826b9a43ac6c9ae702f5a755cb3eeb1804` |
| `review-control.runs` | `c037ab7fb86c7dfa47cc31f663c0db091b3072c745c76537050232c7eecfcb9e` |
| `review.receipts` | `da19098f42cf7fc1ee0ff6e8732150d47488eecadd07c2ee517cd871ee47b78f` |
| `review-control.receipts` | `a8c419d98c6d8f57d7a31dd738d12a6c0f11e16b4c22b56117125a1a7dc8a21a` |
| [review/evidence.json](results/receipts/review/evidence.json) | `f4f725e2b20dd6baff173d33861a7368ac1ed692e5546f5505511afe652aebaf` |
| [review-tight/evidence.json](results/receipts/review-tight/evidence.json) | `b3435bbd841602d7c3ff137d86d985e3f321abfe830f7979e95aea719512e828` |
| `control-review.json` | `dce157d797ab77cb74d2168d9d22cf9b764229ea9191472a6ad0bf3e6813a2c3` |

以下复算沿用已生成的作业清单。输出放到新目录，保留原件。原机分别使用 `review`、`review-tight` 和 `control-review.json` 作输出名。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E2"
export CUDA_VISIBLE_DEVICES=''
a="$IVT_RUNS/E002/analysis"
out=$(mktemp -d "$a/recheck.XXXXXXXX")
args=(--panel "$IVT_RUNS/E002/real-review" --panel-sha256 9dbe8317b4b1eea71c4d199a172cf20119df60de2c16a4d44a6dbe315c94d0ad
      --prelock-sha256 9848cbaf2798d15b127c9b45c99a9883f63ac2bb85f8a534ca2522e8043b2e3c
      --calibration-sha256 3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146)
for mode in effects matchcheck; do
    "$PY" -B -m diagnostics.receipts "${args[@]}" --runs "$a/review.runs" \
        --output "$out/$mode" --scope all --analysis "$mode" \
        --final-sha256 1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67
done
"$PY" -B -m diagnostics.controlscore "${args[@]}" --original-runs "$a/review.runs" \
    --control-runs "$a/review-control.runs" --output "$out/control-review.json"
```
