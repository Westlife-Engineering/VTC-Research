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
| E007 | [Vicuna-13B 两阶段训练 Fourier-256 与 Fourier-64](E007-llava-13b-finetune/README.md) | Tier 3 准备就绪（模型、全量数据与训练环境已验收，短跑与训练待验收） | — | 在 gpu41 4×3090 完成 256 档 20 步短跑验收，并衔接正式 Stage 1/2 微调。 |
| E008 | [Qwen2.5-VL-3B 全参 Fourier 三预算微调](E008-qwen25vl-3b-fourier-finetune/README.md) | 已暂缓（gpu41 短跑、全量数据与 3B 断点闭环已验收；待高阶大显存/NVLink 显卡复用） | gpu41 八卡 RTX 3090 无 NVLink（NCCL 2.30 GB/s）下，全参 738K×2 实测 ZeRO-3 65.5 s/步（8.74 天）、ZeRO-2 52.9 s/步（7.07 天）；已修复 transformers 4.51.3 视觉 SDPA 稠密 O(L^2) 掩码（CPU 等价性已验，GPU 提速未复测）。 | 保留完整资产与代码待 A100/H100 等大显存 NVLink 节点启用（推荐 ZeRO-1 + 大微批 + 块对角 SDPA）；当前先在 gpu39 用 Vanilla 与官方 0.67 推进工业基准评测。 |
| E009 | [Qwen2.5-VL-3B 工业异常检测与 256 token 压缩](E009-industrial-ad/README.md) | 两库单图与 MMAD 七任务 11 配置均已完成，官方评分通过 | VisA 上 P61 比 Fourier 净多检出 81 张微小缺陷，误报多 7 张。MVTec AD 的微小召回差区间跨零。MMAD 双图 Fourier 各 256 行得 68.35%，比保留完整参考高 0.65 个百分点。相对无参考，描述提高 3.45，定位下降 1.46 个百分点。 | 审阅参考图对描述和定位的不同影响，以及缺陷格覆盖的关联边界。 |
| E010 | [工业缺陷的视觉特征频带与空间定位](E010-defect-frequency-localization/README.md) | 六库主实验完成，56,500 张有效异常图 | 低频在两模型六库的平均 AUROC 均超过 0.5。DINOv2 中低频在 69 个产品分层均高于 0.5，KSDD2 低频更高。 | 审阅定位排序和 AP 的分歧，面积分组暂缓。 |

<!-- END GENERATED INDEX -->
