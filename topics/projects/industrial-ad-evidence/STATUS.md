---
topic_id: industrial-ad-evidence
title: 工业异常检测的视觉证据与计算分配
category: project
status: paused
execution_milestone: small-scale-eval-done
started: '2026-12-27'
updated: '2026-12-27'
next_step: E001 初探已收口，暂停新实验。保留按字段补读、跨问复用和可复查的定位作为重开方向
---

# 当前状态

**E001 在 gpu39 的 Tier 3 初探已收口。** 2026-12-27 按用户要求完成在途和已排定的收尾组，停止派发，当前无运行中或排队实验。计划保留为长期研究框架。文档中提出的开放问题和重开条件均未排期。

[阶段结论与开放问题](FINDINGS.md) · [一页拓扑](TOPOLOGY.md) · [全部分支回顾](experiments/E001-budgeted-evidence/results/review/README.md) · [逐次决策](experiments/E001-budgeted-evidence/TREE.md) · [运行覆盖](experiments/E001-budgeted-evidence/results/review/COVERAGE.md)

## 阶段取舍

- **优先保留按字段取证。** [报告写框时恢复细节](experiments/E001-budgeted-evidence/results/reportbank/REPORT.md)能在固定描述的条件下改变指向。[另一模型根据描述复查](experiments/E001-budgeted-evidence/results/referral/REPORT.md)时，找对照片与指中缺陷有不同的细节需求。需要区分从缓存中补读、重编原图与重新拍摄的代价。
- **保留跨模型机制，暂缓固定处方。** [同批交叉](experiments/E001-budgeted-evidence/results/latejoin/RELAY.md)显示直接读图和传递证据的文字位置可以不同。[层段](experiments/E001-budgeted-evidence/results/layerbudget/REPORT.md)与[局部缓存近似](experiments/E001-budgeted-evidence/results/localresponse/REPORT.md)的效果依赖架构。跨问题复用应验证新问题、实际改答和整件交付。
- **暂存单检测器精调、单看置信度的复查和只追求分差的训练。** [独立视觉](experiments/E001-budgeted-evidence/results/review/DINO.md)保留分层宽度、采样相位、正常参照和替换验证。后续有新任务或新证据时再看它们能否改善多模态任务中的失误。

## 哪些事做到了

| 维度 | 截点状态与证据 |
|---|---|
| 阅读 | partial。按[文献记录](literature/visual-evidence.md)、[候选检索](literature/exact-search.md)、[相位与重叠](literature/phase-and-overlap.md)等注明的章节和版本为限，没有完成全领域新颖性排查。 |
| 实现与资源 | gpu39 开发路径已执行，相关开发资源 ready。[入口和代码来源](experiments/E001-budgeted-evidence/README.md) · [3B 与 7B 重放](experiments/E001-budgeted-evidence/results/layerbudget/REPORT.md) · [跨架构](experiments/E001-budgeted-evidence/results/llavadepth/REPORT.md) · [MMAD 清单与分组](experiments/E001-budgeted-evidence/results/multitask/DATA.md)。可追溯版本以各 Run 记录和仓外快照为准。 |
| 执行 | small-scale-eval-done，最近登记为 [RL01-score](experiments/E001-budgeted-evidence/results/runs/20261227T134802Z-gpu39-4e85ed58d22e441aac459bc9da44ae72.json)，passed。最后的模型运行及条件见 [RL01 索引](experiments/E001-budgeted-evidence/results/localresponse/RUNS.md)。无独立确认或部署承诺。 |
| 追溯 | [Q20](experiments/E001-budgeted-evidence/results/integrity/README.md)核 3,646 条登记，3,478 通过、161 失败、7 未完成，0 错误，2 项历史提示。含中断上界共 88.77324 GPU·h。失败和历史中断不计作成功。 |

**样本边界。** 开发材料存在历史接触。Real-IAD 的独立校准、同品预留件和六个迁移产品未纳入本项目选型或推理。早期混合清单曾整体解析，部分工件曾做完整性解码。[交接演练](experiments/E001-budgeted-evidence/results/sealproof/CUSTODY.md)只验证开发流程。[跨数据登记更正](experiments/E001-budgeted-evidence/results/vten/REPLAY.md) · [旧项目接触](experiments/E001-budgeted-evidence/results/stability/REPORT.md) · [P0](experiments/E001-budgeted-evidence/results/roles/README.md) · [P1](experiments/E001-budgeted-evidence/results/roles/extension.md) · [同源正常池](experiments/E001-budgeted-evidence/results/roles/trainfit.md)

## 2026-12-27 决策沿革

从[最初四个想法](IDEAS.md)和[历史设定审查](designs/assumptions.md)出发，先用正常参考、真实异常和受控编辑研究证据分配及成本。随后对独立视觉、首分与语言读出做[阶段复盘](experiments/E001-budgeted-evidence/results/review/DEVELOPMENT.md)，将[初探计划](experiments/E001-budgeted-evidence/PLAN.md)明确为面向工业 MLLM 的广泛机制探索。转入同题换图、同图多问、局部复查、跨件推理与重拍更新。最后按用户指令在本阶段收口。
