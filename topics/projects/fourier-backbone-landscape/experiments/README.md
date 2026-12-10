# Fourier 实验索引

用问题区分实验，用 Run 区分每次执行、失败重试、评分器变更与复验。E004、E005 共享 E003 下的诊断实现与证据，按各自问题独立登记。

<!-- BEGIN GENERATED INDEX -->

| ID | 实验 | 状态 | 核心结论 | 下一步 |
| --- | --- | --- | --- | --- |
| E001 | [Fourier–Qwen 复现与质量、效率补测](E001-qwen-fourier-reproduction/README.md) | 已完成质量与单页测速 | Fourier-0.67 在配对 OCRBench 与 DocVQA 上均低于 Vanilla。 | 若旧数据盘恢复访问，补存历史原件。 |
| E002 | [Fourier–LLaVA 多预算复现](E002-llava-fourier-budget-sweep/README.md) | 五臂质量与测速已验收，单卡 RTX 3090 延迟已复核 | 五臂完成同协议评测，Vanilla 的 ScienceQA-IMG 得分仍偏离论文。 | 追查协议差异时参见 E005。 |
| E003 | [LLaVA 同预算多方法基线](E003-llava-baseline-comparison/README.md) | 六臂评测与重评分已验收，单卡 RTX 3090 延迟已复核 | RefCOCO 主表采用标准 UNC val 与原图坐标，DocVQA 使用多参考 ANLS。 | 跨方法比较沿用已审计的评分口径。 |
| E004 | [RefCOCO 位置映射诊断](E004-refcoco-position-mapping/README.md) | 冻结子集诊断已验收 | 恢复原位置提高了 CDPruner 和 VisionZip 在冻结子集上的定位准确率。 | 待决定是否扩大样本并检验选点差异。 |
| E005 | [ScienceQA-IMG 图像预处理诊断](E005-scienceqa-preprocessing/README.md) | 预处理诊断已验收 | 中心裁剪降低本机 Vanilla 准确率，官方题面与解析器仍未消除论文余差。 | 取得历史环境后再复核余差。 |
| E006 | [LLaVA-1.5-13B GQA 复现与 OCRBench 规模对照](E006-llava-13b-ocrbench/README.md) | GQA 与 OCRBench 1,000 题已验收 | 13B OCRBench 全量从 337 降至 310，六类纯文字识别合计持平。 | 本轮已完成，详见结果与逐题证据。 |

<!-- END GENERATED INDEX -->
