# E002 · Real-IAD 封存复核题单

按 [E002 计划 §1–3](PLAN.md) 和[共用协议 §2](../MLLM-EVALUATION.md)预先登记可用选择器、问题、效应方向、子组和判据。设计组、S0 选模和报警校准的证据摘要随预锁定文件固定。取样实现只在 CPU 合成数据上验证。真实复核取样和推理随后按授权执行。

## 预锁定

在 E002 目录准备 `review-spec.json`。文件路径可相对于规格文件所在目录。摘要取自已登记的源证据。以下路径及字段值是模板，运行前填入实际文件、摘要、选择器和设计组确定的完整判据。

```json
{
  "data_lock": {"path": "/run/E003/real-s0/data/lock.json", "sha256": "<data-lock-sha256>"},
  "artifacts": {
    "design": {"path": "/run/E002/real-design/summary.json", "sha256": "<design-summary-sha256>"},
    "selection": {"path": "/run/E002/analysis/design/evidence.json", "sha256": "<design-evidence-sha256>"},
    "matchcheck": {"path": "/run/E002/analysis/design-tight/evidence.json", "sha256": "<matching-evidence-sha256>"},
    "power": {"path": "/run/E002/analysis/design-power/evidence.json", "sha256": "<power-evidence-sha256>"},
    "timing_source": {"path": "/run/E001/scoring/wall-time/summary.json", "sha256": "<design-timing-sha256>"},
    "timing_power": {"path": "/run/E001/scoring/time-power/summary.json", "sha256": "<timing-power-sha256>"},
    "training": {"path": "/run/E003/real-s0/formal/final.json", "sha256": "<training-final-sha256>"},
    "calibration": {"path": "/run/E002/calibration.json", "sha256": "<calibration-sha256>"}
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
