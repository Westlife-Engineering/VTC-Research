# Visual Token Compression Research

本仓库研究多模态模型的视觉 token 压缩。多数方向停留在文献、查新和设计阶段；正式项目另外保存实验协议、可执行入口、结果和证据。

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 哪些问题已进入实验、哪些仍值得探索 | [课题总览与研究关系](topics/README.md) |
| 如何判断一个压缩设计或挑选历史对照 | [VTC 分析框架](knowledge/framework.md) · [领域版图](knowledge/landscapes/2026-vtc-landscape.md) · [经典研究索引](knowledge/classic-vtc/INDEX.md) |
| 阅读已有选题与会议分析 | [ICCV 调研](knowledge/venue-analysis/iccv-2027/ICCV-TASTE.md) · [NeurIPS 调研](knowledge/venue-analysis/neurips-2026/README.md) |
| 如何比较质量、测速、保存运行证据 | [评测](protocols/benchmark-evaluation.md) · [测速](protocols/latency-measurement.md) · [复现与证据保存](protocols/reproducibility.md) |
| 如何协作与查找历史入口 | [仓库协作约定](AGENTS.md) · [迁移路径](protocols/migration.md) |

## 跟读一次 Fourier 定位实验

从[课题当前裁决](topics/fourier-backbone-landscape/STATUS.md)进入[定位发现](topics/fourier-backbone-landscape/FINDING.md)，在[诊断报告](topics/fourier-backbone-landscape/experiments/other-algorithms-baselines/DIAGNOSTICS-REPORT-GPU39.md)对照全量原版结果与冻结子集实验，再查[结构化依据](topics/fourier-backbone-landscape/experiments/other-algorithms-baselines/diagnostics/records/original-methods.json)。标准 UNC val 和诊断子集各有自己的样本分母。

模型、数据、原始逐题预测和大日志保存在执行服务器。历史文献的本机链接约定本仓库与只读 `MLLM/` 并列。
