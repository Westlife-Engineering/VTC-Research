# Fourier 实验索引

用问题区分实验，用 Run 区分每次执行、失败重试、评分器变更与复验。E004、E005 共享 E003 下的诊断实现与证据，按各自问题独立登记。

<!-- BEGIN GENERATED INDEX -->

| ID | 实验 | 状态 | 核心结论 | 下一步 |
| --- | --- | --- | --- | --- |
| E001 | [Fourier–Qwen 复现与质量、效率补测](E001-qwen-fourier-reproduction/README.md) | 已完成质量与单页测速 | Fourier-0.67 在配对 OCRBench 与 DocVQA 上均低于 Vanilla。 | 若旧数据盘恢复访问，补存历史原件。 |
| E002 | [Fourier–LLaVA 多预算复现](E002-llava-fourier-budget-sweep/README.md) | 五臂质量与测速已验收 | 五臂完成同协议评测，Vanilla 的 ScienceQA-IMG 得分仍偏离论文。 | 追查协议差异时参见 E005。 |
| E003 | [LLaVA 同预算多方法基线](E003-llava-baseline-comparison/README.md) | 六臂评测与重评分已验收 | RefCOCO 主表采用标准 UNC val 与原图坐标，DocVQA 使用多参考 ANLS。 | 跨方法比较沿用已审计的评分口径。 |
| E004 | [RefCOCO 位置映射诊断](E004-refcoco-position-mapping/README.md) | 冻结子集诊断已验收 | 恢复原位置提高了 CDPruner 和 VisionZip 在冻结子集上的定位准确率。 | 待决定是否扩大样本并检验选点差异。 |
| E005 | [ScienceQA-IMG 图像预处理诊断](E005-scienceqa-preprocessing/README.md) | 预处理诊断已验收 | 中心裁剪降低本机 Vanilla 准确率，官方题面与解析器仍未消除论文余差。 | 取得历史环境后再复核余差。 |
| E007 | [Vicuna-13B 两阶段训练 Fourier-256 与 Fourier-64](E007-llava-13b-finetune/README.md) | Tier 3 准备就绪（模型、全量数据与训练环境已验收，短跑与训练待验收） | — | 在 gpu41 4×3090 完成 256 档 20 步短跑验收，并衔接正式 Stage 1/2 微调。 |
| E008 | [Qwen2.5-VL-3B 全参 Fourier 三预算微调](E008-qwen25vl-3b-fourier-finetune/README.md) | 已暂缓（gpu41 短跑、全量数据与 3B 断点闭环通过） | gpu41 8×3090（无 NVLink，NCCL 2.30 GB/s）实测 ZeRO-3 65.5 s/步、ZeRO-2 52.9 s/步；已修复视觉 SDPA 稠密掩码并通过 CPU 三档等价验收。 | 保留全套代码与资产待高阶大显存/NVLink 节点复用；先回 gpu39 用 Vanilla 与官方 0.67 跑工业基准。 |

<!-- END GENERATED INDEX -->
