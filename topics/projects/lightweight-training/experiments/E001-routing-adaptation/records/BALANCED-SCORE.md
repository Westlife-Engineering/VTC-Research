# 同题平衡块的绑定评分

2026-12-28 · gpu41 · Tier 3 CPU · [清单](BALANCED-BINDING.md) · [评分器](../lt/balanced_score.py) · [测试](../tests/test_balanced_score.py) · [原菜单诊断](BINDING-AUDIT.md)

## 先看哪些读数

**分析约定（workspace-inference）。** 保留完整面板为主分母，另看完整块。每个开发组 192 件，每件只请求一次绑定题，按第一个输出 token 原样匹配正确字母。可见、正常、不可见的分母分别为 96、48、48。阴性包含正常与缺陷不可见。完整块有四件可见、两件正常、两件不可见，四个具体答案各对一次。余块仅有对角两个正确具体答案及两件阴性。

- **固定题面能否解释回答。** 若答案只由当前问题文字确定，同题正负双图全对必为零。看 `group=pair,metric=both_correct`。完整块的可见件中，固定题面选一个具体项，类型与象限分项各对一半，联合恰对四分之一。看 `scope=full,group=visible` 的 `forced_type / forced_loc / forced`。全组混有余块，联合上限是 26/96。
- **只看题面和正常参考能否解释回答。** 在 1-shot 下取 `match=same_first`，2-shot 取 `same_both`。保留同一对正负图输入的参考完全相同的样本，再看双图全对。任一成功都与固定题面及参考的确定性回答不相容。这个推论假设请求独立且后端确定，不排除待检图中的产品、背景或采集差异。按支持筛选后候选频率可失衡，重新读 `ceilings.csv`。
- **一个正确属性是否足够。** 同一完整块内，固定题面并只知道真实类型，或只知道真实象限，每个属性值仍对应两个具体答案。只依赖题面和其中一个真属性的确定性规则每块至多对两件。看 `scope=full,group=block` 的 `three_direct` 与 `three_forced`，分别统计实际首 token 和屏蔽无可见缺陷后至少答对三件的块数。待检图和参考可能提供额外信息。独立识别两个属性再拼接也能答对四件，故此处不能单独证明关系绑定机制。

## 输入核查与输出

先以两张支持读清单，保存完整配对身份。按实际 shot 验证预测中使用的支持及相应视觉特征。逐题对齐当前清单、工件、视角、题面、语义、选项顺序、真值及首 token ID。核对配置、加载权重摘要、同一参考的视觉特征、视觉token 数、位置、真实请求顺序与完整覆盖。来自动作 `eval` 的 Run 必须成功退出且只问 binding。多清单 Run 校验总预测和布局，再按题 ID 投影指定面板，核对传入的面板文件与总预测中对应记录逐字节一致。若已登记原始证据，复查证据摘要。合法首 token 若不在候选最大分之列则拒绝评分，候选并列允许。首 token 无效留在分母，计为错误且未报警。

`arm.csv` 和 `paired.csv` 共用以下键。分母为当前读数的有效单位数 `n`，其来源块数在 `blocks`。每次只在一份清单上评分。

| 列 | 含义 |
|---|---|
| `scope` | `all` 全组、`full` 完整块、`residual` 余块。 |
| `match` | `all` 不筛，`same_first` 首张支持相同，`same_both` 两张支持按顺序均相同，`different_first` 首张不同。前两种相同支持条件有交集。 |
| `group` | `all / visible / negative / normal / invisible / tiny` 按工件。微小指可见且掩码少于图面积的 0.25%。另有 `pair` 按指定正负对，`block` 按题面。正常、不可见、微小和块汇总仅在 `match=all` 输出。 |
| `metric` | 实际答对 `accuracy`，选择具体项 `alarm`，无效首 token `invalid`。可见件另看具体候选最高分的联合及分项命中。并列取最靠前字母，`tie` 报并列频率，`tie_credit` 对并列最高的选项均分权重。 |
| `group=pair` | `both_correct` 要求阳性具体回答正确且阴性正确，`both_classified` 只要求阳性报警且阴性正确。`positive_margin_higher` 比较两图的最高具体 logit 减无可见缺陷 logit，阳性须严格更高。`same_forced` 为两图首选具体组合相同。`negative_forced_target` 用正图答案衡量阴性图强制选择，`forced_gain` 为正图与阴性图选中正图真值的比例差。 |
| `group=block` | 各块等权。`balanced_accuracy` 为块内阳性准确率与阴性准确率的均值。`mean_visible / mean_forced / mean_both` 分别平均各块阳性首答正确率、具体组合正确率和双图全对率。`all_direct / all_forced / all_pairs` 要求块内阳性首答、强制具体选项、正负两侧分别全对。`multiple_forced` 表示块内首选过至少两种具体组合。 |

当前臂与自选基线逐项对齐，以当前臂减基线。每个分层按 `block_id` 有放回抽同样多的块，每次抽中带入该块所有符合条件的单位，按本次实际分母求值。各臂共用抽样，差值区间取配对差的 2.5、97.5 百分位。只有一个块时区间留空。默认重抽 2,000 次。余块只有四个，区间作为描述。未校正多重比较，不能外推到产品或重训变异。跨臂 `up / down` 是指标上升或下降的单位数，部分二值成功事件另记 `rescued / lost`。

`blocks.csv` 保存每块直接答对、强制命中、正确拒绝、双图全对及首选具体组合数。`ceilings.csv` 对当前分母用本组标签逐组查众数，`side` 为只按题面或另给产品、首张参考、两张参考身份的分组方式。`max_hits` 是样本内确定性查表上限，分组很稀时也会很高，`singletons` 记录只有一个样本的组数。它不估计新图上的泛化。输入、微批、来源、完整性和输出摘要见 `summary.json`。

## 使用与核验

先在 E001 目录加载 `source env.sh`。正式评分使用 [登记器](../lt/records.py) 的 `--variant balanced --panel bind_dev1 --base wide --adapter m512`，搭配 `--score` 的推理标签和 `--name` 的评分标签。以下直接调用示例为 unverified，`PRED` 是一组已完成 Run 的目标预测绝对路径，`OUT` 是新目录。

```bash
timeout 1200 taskset -c 16-18 "$LT_PY" -B -m lt.balanced_score \
  --manifest "$LT_ROOT/manifests/bind_dev1.jsonl" --pred "${PRED[@]}" \
  --out "$OUT" --shot 1 --bootstrap 2000 --seed 20261228 --base wide --adapter m512
```

**CPU 流程核验（local-measurement）。** gpu41 CPU 16–18，0 GPU·h，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。评分器 SHA-256 为 `fe1dccd5a7c36ec38d0fd1a1c21e06aebccfaa6c2df90f07f618ddd97d743bbd`。执行证据目录为 `$LT_ROOT/scores/binding-check-20261227T221231Z-gpu41-1a834fc1-9899-49dc-8606-32bb2ec120fa/`。

- 执行 `timeout 120 taskset -c 16-18 "$LT_PY" -B -m unittest discover -s tests -p 'test_balanced_score.py' -v`。前两次模拟记录分别缺少 `kextra` 与 `source_hash`，补齐模拟记录后 6 项测试通过，评分器未放宽条件。包含坏块、错配、乱序、支持错位、无效首 token、并列和按块配对。日志 `tests-03.log` SHA-256 为 `7bc87b605ee6fe41a70341231cf91e5b921c407177e3d644be44aaa7cffefe0d`。
- 用四份锁定清单和三种合成响应调用 `tables`，固定取首个具体字母、已知可见性后选择首个具体字母或阴性、全部答对。用默认重抽参数核对全组、完整块、余块和支持匹配分母。两开发组按题面、题面与产品、题面与首张支持查众数的上限分别为 96、97、148 和 96、99、149，分母均为 192。首张支持相同与两张支持均相同对应同一批配对，每组 43 对，完整块各 37、40 对。日志 `check-01.log` SHA-256 为 `68401c97558cfe1d76fe8d3310caf6112520f6dbf6d9b69d885fe6458913874f`。这些核验只说明评分流程符合约定。

### H1 异预算参照

初版要求所有路由的实际视觉token 数完全相同。H1 将 Full 与压缩路由写在同一 Run，故追加分列。各臂参考图的数量和每张预算仍须一致，所有非 Full 路由的待检预算必须相同。Full 须覆盖整个待检网格，只作参照。臂、块及配对表保留实际 `kq / kr / total` 和 `full_reference`。配对表另列基准的 `base_*`、`same_budget`、`comparison`。常规比较只看 `matched`，异预算明确记为 `unequal_budget_reference`。H1 计划的两个预算为待检 64 或 256，加参考 16，总计 80 或 272 个视觉token。此处只报语言模型入口的视觉token 数，不据此换算时延。

新版评分器 SHA-256 为 `8caa67bb7d614702ed8767b6c7c307f43125183ec640d2dd574576fd9a63aa64`，沿用前述单测命令，7 项通过，包括跨预算标记及非 Full 和参考预算漂移拒绝。原目录 `tests-04.log` SHA-256 为 `eb9eb56fa71d55d82f916ed0cad028948f79bc6fc7e130ebf1f3d4d237fdc699`。
