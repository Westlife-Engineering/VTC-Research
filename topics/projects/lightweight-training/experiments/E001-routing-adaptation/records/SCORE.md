# E001 · Real-IAD 开发题评分

2026-12-28 · [评测范围](../EVALUATION.md) · [报警与辨认](../ROUTING.md#共用偏离图与诊断) · [读入与核验](../lt/score_io.py) · [评分](../lt/score.py) · [单测](../tests/test_score.py)

## 一次评分覆盖同一份题单

以下为使用示例（unverified，`PRED` 数组由当次 Run 提供）。在实验目录执行，每次用新的输出目录。

```bash
source env.sh
timeout 1500 taskset --cpu-list 16-19 "$LT_PY" -m lt.score \
  --manifest "$LT_ROOT/manifests/dev1.jsonl" --pred "${PRED[@]}" \
  --shot 1 --fields vis type loc binding --base-route global --base-adapter none \
  --bootstrap 2000 --seed 20261228 --out "$LT_ROOT/scores/$RUN_ID"
```

- 题单、评测角色、参考策略和训练种子分开评分。清单预留两张正常参考，1-shot 逐题校验第一张，2-shot 校验完整有序列表。支持图按产品和机位固定。每个 `(adapter, route)` 必须完整覆盖所选题型的所有合格问题。按题 ID 合并预测分片，允许重排并记录原顺序状态。重复或缺题、题面哈希不符、回答索引不符、支持错位和非有限 logits 均中止评分。空字符串或非法首 token 计错。
- `lt-real-v1` 独立复核题 ID、英文题干、选项、语义答案、组合题和源标签。每题仅核对题单英文 prompt 的 UTF-8 摘要，宿主对话模板、图片内容、权重、训练步骤与压缩向量须另验 Run 配置和原始证据。原始预测只传实际首 token、选项 logits 和核验元数据。有效字母的候选分数若低于其他字母，`greedy_conflicts` 计数，先查解码与记录。
- `summary.json` 记录输入、输出和评分器 SHA-256，Python、NumPy、命令、各臂待检、参考、额外视觉token 的联合分布及缺失对照。每臂全题平均和范围附在 `arm.csv`。仅比较样本、协议和推理预算匹配的路由。Full 可作异预算参照，`same_budget` 按每题各槽的视觉token 数逐一校验，不能推断耗时。附加视觉token 用 `kextra`，缺省 0。

## 如何读表（workspace-inference）

`first` 为主，要求完整首 token 严格等于大写答案字母。`constrained` 只在候选字母中取最高 logit，同分按题单顺序，作诊断。比率取 0–1，换算百分点差需乘 100。无合格题或无合格对照不出对应记录。

| 表 | 解释 |
|---|---|
| `arm.csv` | `vis` 的 `alarm` 在 normal 上为误报率，在 visible 与 tiny 上为召回率，另列 invisible。类型、象限、联合题的 `alarm` 为报出具体属性的比例，含具体错项。`accuracy` 为答对率，`invalid` 单列。可见件上 `specific_top1`、`specific_rank` 在屏蔽无缺陷选项后按全部合格样本算，名次从 1 开始，并列取平均。 |
| 同图联合 | `type_loc` 要求类型、位置两题均对，`singles` 再含可见性，`all_fields` 再含联合题。`binding` 单列一次作答的正确率。只在所需题目都存在时计分。 |
| `paired.csv` | 基线路由换成当前路由，或基线 Adapter 换成当前 Adapter，另一轴固定。delta 为当前减基线。`rescued / lost` 只统计准确率和屏蔽后首选准确率的错转对和对转错。`up / down` 表示数值升降，名次和误报率越低越好。 |
| `transitions.csv` | 正常、不可见、可见、微小子组分别统计无缺陷、具体正确、具体错误、无效之间非零转移。可见性题的具体项为 Yes。微小是可见的子集，沿用 [E002](../../../../efficient-industrial-vtc/experiments/E002-defect-context/QUESTIONS.md) 原图掩码非零像素乘 400 严格小于 1024² 的定义。 |
| `interaction.csv` | 每个完整四臂组合计算（候选路由减基线路由）在当前 Adapter 与基线 Adapter 下的差中之差。翻转要求这两个差异异号。换 Adapter 后每条路由的逐题预算一致才有 `same_route_budget=True`。翻转是复查信号，需在独立开发件或种子上复核。 |

默认按各指标合格的 `group_id` 等概率有放回抽样 2,000 次，同次抽样所有臂共用，保留工件内全部观测，以抽中观测总数为分母。取 2.5 和 97.5 百分位作描述区间，少于两个工件或 `--bootstrap 0` 留空。未校正多重比较。

## CPU 核验（local-measurement）

gpu41，禁用 GPU，0 GPU·h，Python 3.10.18、NumPy 1.24.4，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。在 `~/vtc-runs/lightweight-training/E001-routing-adaptation/logs/score-20261227T211847Z-gpu41-4e207776-657f-4547-b203-d10401a89856/` 留有源码、命令 `check.sh`、`check.py`、环境与摘要。`test.log` SHA-256 为 `83f82afb5be9dc79f6ea8f0e730d2cff7aa5e0321356ba4db355a2fd98e3e327`。

7 项合成单测通过。另核验两个 shot 下的六份题单，smoke 为 warm 前 8 件，warm、route、tune、dev1、dev2 工件组互斥。两份开发题各 192 件、768 题，每份正常 48、不可见 48、可见 96，微小分别 68 和 73。用 dev1 题单和人工设定的对错模式检验配对重抽与排名翻转。评分器模块 `smoke-passed`，本次仅核验评分流程，模型任务质量以真实预测另计。
