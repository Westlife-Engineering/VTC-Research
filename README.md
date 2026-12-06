# Visual Token Compression Research

本仓库研究多模态模型的视觉 token 压缩。多数方向停留在文献、查新和设计阶段；正式项目另外保存实验协议、可执行入口、结果和证据。日常实验使用实验室的 gpu39、gpu41，按显存、空闲卡和已有环境选择。

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 哪些问题已进入实验、哪些仍值得探索 | [课题总览与研究关系](topics/README.md) |
| 如何判断一个压缩设计或挑选历史对照 | [VTC 分析框架](knowledge/framework.md) · [领域版图](knowledge/landscapes/2026-vtc-landscape.md) · [经典研究索引](knowledge/classic-vtc/INDEX.md) |
| 哪些论文读过、哪些方案已被否决 | [跨课题调研索引与复议条件](knowledge/research-reuse.md) |
| 阅读已有选题与会议分析 | [ICCV 调研](knowledge/venue-analysis/iccv-2027/ICCV-TASTE.md) · [NeurIPS 调研](knowledge/venue-analysis/neurips-2026/README.md) |
| 如何比较质量、测速、保存运行证据 | [评测](protocols/benchmark-evaluation.md) · [测速](protocols/latency-measurement.md) · [复现与证据保存](protocols/reproducibility.md) |
| 如何协作与查找历史入口 | [仓库协作约定](AGENTS.md) · [迁移路径](protocols/migration.md) |

## 跟读一次 Fourier 定位实验

1. 从[课题当前裁决](topics/projects/fourier-backbone-landscape/STATUS.md)进入[经验证的发现](topics/projects/fourier-backbone-landscape/FINDINGS.md)。
2. 阅读 [E004 位置映射实验](topics/projects/fourier-backbone-landscape/experiments/E004-refcoco-position-mapping/README.md)与[诊断对照表](topics/projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)，区分标准 UNC val 和 955 条表达式的冻结子集。
3. 查阅[位置矩阵分析 Run](topics/projects/fourier-backbone-landscape/experiments/E004-refcoco-position-mapping/results/runs/legacy-gpu39-refcoco-position-analysis.json)、[单臂 RPME 推理 Run](topics/projects/fourier-backbone-landscape/experiments/E004-refcoco-position-mapping/results/runs/legacy-gpu39-diag-refcoco-cdpruner-rpme.json)与[持久化证据回读方法](topics/projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison/results/README.md)。

模型、原始预测与详细日志在各 Run 标明的外部位置。文献页中指向兄弟 `MLLM/` 的相对链接供配套本机知识库使用；浏览 GitHub 时可循同页的一手论文、代码或来源标识查阅。只读知识库的本机校验器支持通过 `MLLM_ROOT` 指定其位置。

## 登记和检查

维护命令与简例见[工具说明](tools/README.md)。更新 Topic 状态或实验运行后，执行 `python tools/build_index.py`，再执行 `python tools/validate_repository.py`。选题、增加计算预算和处置研究方向按项目授权执行。
