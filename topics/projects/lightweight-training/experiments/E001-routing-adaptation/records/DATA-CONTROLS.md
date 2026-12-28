# E001 · 选项换序、同题换图与正常报警线

2026-12-28 · Tier 3 CPU · gpu41 · [真实题单](DATA.md) · [实现](../lt/data_controls.py) · [单测](../tests/test_data_controls.py) · [计分](SCORE.md)

## 用哪份清单

下表为 local-measurement。每份都在 `~/vtc-runs/lightweight-training/E001-routing-adaptation/manifests/`，保留原产品、机位、支持映射和单问语义。每次只读一张待检图，参考固定按机位取第一张或前两张，实际使用的视觉token 数由运行记录。开发换序和配对均复用母清单工件，不增加独立分母。

| 用途 | 首序 | 换序 | 每序工件 | 核查重点 |
|---|---|---|---:|---|
| 独立正常校准 | cal | cal_rev | 480 | 24 产品 × 5 机位 × 4 件，仅 vis |
| 开发一 | dev1 | dev1_rev | 192 | 4 题换序，语义不变 |
| 开发二 | dev2 | dev2_rev | 192 | 同上 |
| 开发一同题换图 | dev1_pair | dev1_pair_rev | 86 | 43 对，阴性含 27 正常、16 不可见，阳性含 29 微小 |
| 开发二同题换图 | dev2_pair | dev2_pair_rev | 86 | 43 对，阴性含 25 正常、18 不可见，阳性含 32 微小 |

**同题换图。** 在各自开发组内按产品和机位精确配对。每个单元按哈希排可见组、正常组和不可见组，优先用正常件，与可见件一对一匹配，不跨开发组借图。每组覆盖 23 个产品。每对复用可见图的题面和选项，实图、支持及真值来自各自原记录。可见真值必须在菜单里，阴性必须能答 No 或无可见缺陷。四题的同对两侧文本均逐字节相同，正确字母不同。两图独立请求。建议按 `pair_id` 汇合两图与两序，比较同对四次全对、可见漏报和阴性误报。正常与不可见分开报告。配对覆盖的产品与缺陷构成受可用阴性限制，不外推全开发集。该对照与 `pair_dev` 同件跨机位监督分开。

**换序。** vis、type、loc、binding 的选项语义分别左循环移动 1、4、2、2 位。按新位置重算正确字母，语义和题干保持不变。控制清单使用 `version=lt-control-v1`，`control` 为清单名。每问有新 `question_id`，另存原图 `parent_question_id`、题面来源 `prompt_question_id` 和 `order_shift`。校准新制题无母题，两个来源字段均为 null。配对额外记录 `pair_id` 与 `mate_view_id`，同对两条连续存放、先后由哈希决定。比同图不同序时用 `view_id` 和题型对齐，不按新题 ID 直接交集。

## 冻结后怎样估报警线

**校准清单只用于已冻结配置的报警读数。** 禁止据此训练、挑路由、调参或挑权重。直接读 [Real-IAD 原校准目录](../../../../efficient-industrial-vtc/experiments/E003-real-iad-scorer/results/DATA.md) 的 `catalog-calibration.jsonl`，校验版本与摘要，排除旧 [E001/E002 共用校准工件](../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/REALSCORE.md) 240 件。旧 `E002/real-design/calibration_images.jsonl` 的 SHA-256 为 `6582ef399e7b40dec0ea4b756fcc5e7cb0fcf16af51e4540fd6bce1e7dd04029`。每个产品尚余 24–52 件五机位全正常工件，按 `SHA-256("42/cal/<category>/<group_id>")` 各取 20 件，每件一个机位。既有训练、开发查询和支持均与校准查询按实物和源摘要排重。使用之前已锁定的 120 个产品机位单元和 240 张 bank 照片，不增补参考。两份校准清单的同件字母位置互换，每份前后各 240 件内所有产品机位组合均有两件、两种首序各一件。

对每个冻结模型、路由、支持档位和预算分别估阈值。按选项语义取 `logit(Yes) - logit(No)`。分别用首序、换序及两序同件分差均值校准，匹配相同读数方式的开发分数。双序须两次独立请求，成本单列。480 件时 5% 和 10% 分别取第 456、432 小值，严格大于门限才报警。并列分差不拆分。实际校准误报率可能更低，开发误报率不受此上限保证。首选完整 480 件，另用前 240 件仅作预先声明的敏感性分析，不择优。不同路由单独重估的结果须与共同零阈值和原始选项答题分开。

`thresholds(margins)` 返回 `5%`、`10%` 两个阈值。`vis_margin(question, logits)` 按语义换算分差。`calibration_table(cal, cal_rev, dev, dev_rev)` 每项输入均为 `(rows, arm)`。先用 [score_io](../lt/score_io.py) 校验完整清单与对应预测。若预测含额外题型，`fields` 应传该次作业实际输出的全体题型。以下为实际推理后的调用示例（unverified，文件路径由 Run 确定）。

```python
from lt.score_io import load_manifest, load_predictions
from lt.data_controls import calibration_table

def panel(path, paths, fields, adapter, route, shot=1):
    files = []
    rows, questions, _ = load_manifest(path, fields, files, shot)
    arms = load_predictions(paths, questions, files)
    return rows, arms[adapter, route]

# cal, cal_rev, dev, dev_rev each come from panel(...) for one frozen configuration.
table = calibration_table(cal, cal_rev, dev, dev_rev)
```

输出六条记录，以 `mode=original/reverse/mean` 和 `target=5%/10%` 区分。记录 `threshold`、`cal_fpr`、`normal_fpr`、`invisible_fpr`、`visible_recall`、`tiny_recall`，并列出各组的 `*_n` 与 `*_alarms`，空组率为 null。微小指可见且前景严格少于图像面积的 0.25%。函数核对图、支持、首序与换序、预测臂和题单绑定。检查点摘要、预处理、视觉token 预算及完整运行配置仍须由调用方按 Run 锁核对。

## 重放和边界

运行端证据目录位于上述 `manifests/controls/`。基线提交 `67c791f3f5a24d0a0986d26682d841d947ef2040`。CPU 8–13，GPU·h 为 0。主环境和历史版本同[数据记录](DATA.md)。本次按该记录的锁读取八个母清单及历史校准图摘要，不读取 Real-IAD 封存复核与整类留出，不接触 MMAD 题目或答案。外部排重沿用原证据的范围。各 Run 由 UTC 日志回填标识、亲缘和命令，见 `controls/receipt.json`，SHA-256 为 `d08bbc796277c73582ae0764e40368349605cc5cdc1e88a3ed06262b76af2e1e`。

```bash
source env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=173
D=$(mktemp -d "$TMPDIR/controls-XXXXXX")
timeout 60 taskset -c 8-13 "$LT_PY" -m unittest discover -s tests -p 'test_data_controls.py' -v
timeout 600 taskset -c 8-13 "$LT_PY" -u -m lt.data_controls --root "$LT_ROOT/manifests" --output "$D"
for f in "$D"/*.jsonl
do
    cmp "$f" "$LT_ROOT/manifests/${f##*/}"
done
```

- `build-v1.log` 与 `replay-v2.log` 记录首次生成和新目录重放。6 个单测通过，八份控制清单共 3,872 道题，逐字节一致。
- `schema-v2.log` 对照原图、工件、支持、选项位移、逐问语义和配对题面。实清单分别用 1-shot 与 2-shot 配固定模拟分差通过接口测试。上述结果仅指制题者自查，不涉及模型任务表现。
- `audit-v1.log` 按同品类比对新增校准件之间以及它们与原查询、支持图之间的 104,400 对灰度缩图。Pillow BOX 缩至 96² 后最小 RMSE 为 2.142/255。10 对位于 1.5–3/255 审查区，含校准内部 1 对、跨 pair_train 8 对、跨 route 1 对。按[原近重方法](DATA.md)补算感知哈希与 OpenCV 面积插值，最小 2.118/255，均未达合并线，详见 `near-v2.log`。不能据此排除所有来源相关性。

| 清单 | 字节 | SHA-256 |
|---|---:|---|
| `cal.jsonl` | 1,012,065 | `ebd46710c5551823a98d2a6b4583573a32bdf9d33b368a3f8fe452a122df55f3` |
| `cal_rev.jsonl` | 1,013,985 | `b233ec2571aac4543dd279e893b29279e741c2c337d650e0aa4485d1d667d96d` |
| `dev1_rev.jsonl` | 956,324 | `445aeebc4d60d27d2101b66583d92c48959293094493d594f9b55347c01c7cc7` |
| `dev2_rev.jsonl` | 955,994 | `c562dfa4459125d81acd9d2a53f0050091c166dc8ebee186eddb8b432fb7cb01` |
| `dev1_pair.jsonl` | 439,630 | `023cf9e10d15ccc01047a05f01e484ef887630522783e6b839c4847da545ee5d` |
| `dev1_pair_rev.jsonl` | 439,974 | `82dc591e16f1fec0aefcc929f988e839806592de1af577008de2b5dc57dd4e4e` |
| `dev2_pair.jsonl` | 438,467 | `25e53b14f0cc8bd6a556bb4ebfd94ddb4c4f916872fdaed5a1dd250e67036f81` |
| `dev2_pair_rev.jsonl` | 438,811 | `2679413fda6dbd2f790adc76710181c312d96c3a6121e915d7b88a982d4f61aa` |
