# 工业 MLLM 压缩之后，哪一步先失效？

2026-12-27 · gpu39 · E001 初探收口　[阶段判断与开放问题](FINDINGS.md) · [逐支回顾](experiments/E001-budgeted-evidence/results/review/README.md) · [详细树](experiments/E001-budgeted-evidence/TREE.md) · [当前状态](STATUS.md)

**最值得保留的是按字段取证的思路。** 一份短表示可能足以说出缺陷类别，写框时仍需细节，验收时又要把多件事实和当前规则结合。判断哪一步需要更多视觉计算，先把这些能力拆开测。

```mermaid
flowchart LR
  A[工件与正常参照] --> B[取样与视觉编码]
  B --> C[合并与缓存]
  C --> D[按问题读图]
  D --> E[描述和定位]
  D --> F[多件比较和推理]
  E --> G[复查和处置]
  F --> G
  G -.补读细节.-> C
  G -.重编或重拍.-> A
```

| 沿图找问题 | 改变判断的对照 | 值得留下什么 |
|---|---|---|
| 取样 | [高清原生](experiments/E001-budgeted-evidence/results/scalespaceqa/REPORT.md)使 7B 四答全对从 27 升至 32/105。新答对的 9 对里，压到 196 行只留住 2 对。 | 专查原先看不见、提高分辨率才获得的能力。回接[采样相位](experiments/E001-budgeted-evidence/results/phasetransfer/REPORT.md)与[分层宽度](experiments/E001-budgeted-evidence/results/reexpand/LAYER.md)。 |
| 缓存 | [完整预填后只在中间一半语言层读图](experiments/E001-budgeted-evidence/results/layerbudget/REPORT.md)，Qwen 3B、7B 与原答相同 404、403/420，LLaVA 为 276。只留前半是 223、250、416。 | 保留跨架构诊断。局部[读数近似](experiments/E001-budgeted-evidence/results/localresponse/REPORT.md)变好，也未必改善整题。 |
| 文字取证 | [同一批 96 答](experiments/E001-budgeted-evidence/results/latejoin/RELAY.md)，末词比换行直接看图多保留 31、16 个原答。无图末步只换四处供体状态，换行反多保留 29、35 个。 | 分开测取证和传递。检验[换候选和答码](experiments/E001-budgeted-evidence/results/valuebind/REPORT.md)后还能否使用。 |
| 定位与复查 | [写到框才恢复细节](experiments/E001-budgeted-evidence/results/reportbank/REPORT.md)，前文不变，中心命中 1→11/24，反向 13→3。[交给另一模型复查](experiments/E001-budgeted-evidence/results/referral/REPORT.md)，听者压缩后照片侧别几乎不变，缺陷命中 35→17/128。 | 既看能否找到工件，也看能否指回部位和[支持原话](experiments/E001-budgeted-evidence/results/phrasebox/REPORT.md)。 |
| 多图与更新 | [同图重复](experiments/E001-budgeted-evidence/results/extentmass/REPORT.md)只改权重，问大和问小的答案偏移方向相反。[重拍后](experiments/E001-budgeted-evidence/results/retakeupdate/REPORT.md)沿用一行过期记录，48 次有 42 次抄旧值。 | 预算分配会影响比较。保留来源、参照和有效期，单查[撤销旧证据](experiments/E001-budgeted-evidence/results/trayproof/REPORT.md)。 |
| 事实与处置 | [阻断图间直读](experiments/E001-budgeted-evidence/results/batchisolate/REPORT.md)，原生按位清点外查的成组成功 62→85/90，直接问条款 8→0。[改签](experiments/E001-budgeted-evidence/results/juicerule/REPORT.md)时，模型读对两项事实仍会选错操作。 | 以应换答和应保持的成组问题检查任务冲突，给定真字段检验规则难度。 |
| 代价 | [3B 短答真删行](experiments/E001-budgeted-evidence/results/layerexit/REPORT.md)选项保持 119/119，整件均时省 9.04%。[晚接图写工单](experiments/E001-budgeted-evidence/results/latecost/REPORT.md)一度省 23.38%，混入漏框。统一开头后省 1.49%，摊热准备估计省 1.2%。 | 各轮内比较。计入生成、复查和被放弃的路径，同时数[救回与改坏](experiments/E001-budgeted-evidence/results/choiceconfidence/REPORT.md)。 |

**四条原始线的去向。** ① 易损性要落到某一问和某种追加动作。② 证据是否足够取决于要交付什么。③ 布局、权重和历史会暗示归属。④ 学习应关注该变与该保持的答案。[逐项论据及反例](FINDINGS.md) · [最初假设](IDEAS.md)

**如何看待研究投入。** [按登记归组](experiments/E001-budgeted-evidence/results/review/COVERAGE.md)，早期视觉、语言与分配 22.21 GPU·h，独立视觉及关联复核 27.63，两组多模态共 38.94。原始时长含失败和中断上界，不能据此计算每个科学问题的成本。保留[独立视觉成果](experiments/E001-budgeted-evidence/results/review/DINO.md)，暂存单系统精调。开发测量为 local-measurement，解释为 workspace-inference。两图各答两种选项次序构成四答，重复提问不独立。
