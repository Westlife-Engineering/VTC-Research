---
experiment_id: E009
topic_id: fourier-backbone-landscape
title: Qwen2.5-VL-3B 工业异常检测与 256 token 压缩
stage: 两库单图已完成，MMAD 补测待执行
finding: "VisA 上 P61 比 Fourier 净多检出 81 张微小缺陷，误报多 7 张。MVTec AD 的微小召回差区间跨零。"
next_step: 按 PLAN.md 补测 MMAD 三任务 11 配置，尚未运行
---

# Qwen2.5-VL-3B 工业异常检测与 256 token 压缩

## 科研问题与运行入口

- [对照与验收计划](PLAN.md)

- [两库主表、配对差值与诊断](REPORT.md)
- [执行命令和证据定位](RUNBOOK.md)
- [运行记录](results/runs.jsonl) · [配置](resolved.json) · [案例清单](results/case_manifest.csv)
