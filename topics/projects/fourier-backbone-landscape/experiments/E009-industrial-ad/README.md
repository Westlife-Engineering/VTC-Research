---
experiment_id: E009
topic_id: fourier-backbone-landscape
title: Qwen2.5-VL-3B 工业异常检测与 256 token 压缩
stage: 两库单图及 MMAD 三任务 11 配置均已完成，官方重评分通过
finding: "VisA 上 P61 比 Fourier 净多检出 81 张微小缺陷，误报多 7 张。MVTec AD 的微小召回差区间跨零。MMAD 的 Fourier 两图均压缩比只压待检图的三任务均分高 1.27 个百分点。"
next_step: 审阅参考图对判别和定位的不同影响，评估是否另取独立批次复核。
---

# Qwen2.5-VL-3B 工业异常检测与 256 token 压缩

## 科研问题与运行入口

- [对照与验收计划](PLAN.md)

- [MMAD 三任务与官方重评分](MMAD-REPORT.md) · [四来源与配对表](results/mmad/tables.md) · [代码与复验](mmad/README.md)
- [两库主表、配对差值与诊断](REPORT.md)
- [执行命令和证据定位](RUNBOOK.md)
- [运行记录](results/runs.jsonl) · [配置](resolved.json) · [案例清单](results/case_manifest.csv)
