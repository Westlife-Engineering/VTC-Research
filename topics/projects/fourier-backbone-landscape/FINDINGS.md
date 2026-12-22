# 主要发现

截至 2026-12-23 · 以下为本机实测（`local-measurement`）。

- **两种编码器的低频响应都能在库级均值上区分缺陷位置。** 56,500 张异常图中，DINOv2 与 CLIP 的低频（k=1–4）逐图平均 Token-AUROC 在六库为 0.602–0.820。DINOv2 中低频（k=5–9）在 69 个产品分层的均值均超过 0.5，但 KSDD2 上低频高出 0.0655。原两库的高频关联方向随模型而异，追加 KSDD2 两者都低于 0.5。结果限于图内定位，不能推断保留频带的压缩收益。[E010 六库配对区间与反例](experiments/E010-defect-frequency-localization/REPORT.md)
- **正常参考对异常判别和定位的影响不同。** MMAD 四来源三任务中，Fourier 加入完整参考后判别提高 1.43 个百分点，定位下降 2.57 个百分点。参考也压到 256 行后，相对完整参考的均分差为 +1.27 [0.80, 1.70] 个百分点。双图 Fourier 512 行与单图 Vanilla 576 行的均分差为 −0.12 [−0.82, 0.57]，图数、权重与视觉计算均不同。锁定版 MMAD 官方重评分和 E001 主解析在全部 196,493 条作答上一致。[E009 MMAD 三任务](experiments/E009-industrial-ad/MMAD-REPORT.md)
- **工业微小缺陷的总检出数会掩盖逐图变化。** Qwen2.5-VL-3B 在 672² 上从 Vanilla 576 行换成官方 Fourier 256 行，VisA 微小组丢失 72 张、救回 62 张，MVTec AD 丢失与救回各 11 张。两库误报数均与各自 Vanilla 相同。相同 256 行的 P61 在 VisA 比 Fourier 多检出 81/722，误报多 7/962。MVTec AD 的微小召回差区间跨零。两库均为既有测试集，Fourier 微调和 P61 正常库同时影响比较。[E009 主表、配对区间与频域诊断](experiments/E009-industrial-ad/REPORT.md)
- **Fourier 压缩对读字和定位的影响不同。** Qwen2.5-VL-3B 和 LLaVA-1.5-7B 压缩后的 DocVQA 得分都下降。LLaVA 从 576 压到 144 个视觉 token，DocVQA ANLS 从 21.45 降到 17.39，同一对模型在标准 RefCOCO UNC val 的定位准确率却从 74.64% 升到 80.09%。[Qwen 配对结果](experiments/E001-qwen-fourier-reproduction/STAGE-2A-REPORT.md) · [LLaVA 原版对照](experiments/E003-llava-baseline-comparison/DIAGNOSTICS-REPORT-GPU39.md)
- **LLaVA 13B 复现了 F144 在场景文字问答的下降，异形文字的增益收至持平。** 576→144 时，场景问答在 7B 和 13B 均下降 8.0 pp（各净少答对 16/200 题），异形文字从 7B 的 +4.0 pp（净增 2/50 题）收至 13B 的 0.0 pp（1 道变对、1 道变错）。13B 原版异形文字为 42/50，距满分 8 题。单题即 2 pp。范围限于这两套官方发布系统和所测题类。[7B / 13B 对比表](experiments/E002-llava-fourier-budget-sweep/REPORT.md#7b--13b-质量对照) · [逐题证据与代表例](experiments/E006-llava-13b-ocrbench/REPORT.md)
- **全量 OCRBench 的下降集中在问答和信息抽取。** 13B 的 576→144 对照为 337→310 / 1,000，相对同规模原版下降 2.7 pp，7B 下降 2.1 pp。13B 的场景文字问答、文档问答和关键信息抽取合计净少答对 27 题，六类纯识别合计 165→165 / 300。该结果覆盖 OCRBench v1 test 和两套官方发布系统。[十类全量与逐题证据](experiments/E006-llava-13b-ocrbench/REPORT.md#ocrbench-v1-全量汇总)
- **压缩主要省在模型开口前。** 单张 RTX 3090 上，LLaVA 从 576 压到 36 个视觉 token，这一页的首 token 加速 2.22 倍，生成 64 个 token 全程只加速 1.06 倍。尤其从 F64 再压到 F36，整段平均只省 0.79 ms，文档质量却继续下降。同为 144 个 token 时，五种方法的语言模型读入耗时都约 64 ms，首 token 的差距主要出在此前的压缩步骤。[单卡分段实测](reports/gpu41-single-gpu-latency.md)
- **保留哪些图像特征之外，还要看模型把它们放在哪里。** 在固定的 955 条 RefCOCO 表达式上，保留同样的特征，按原图位置重新编号，CDPruner 定位准确率从 3.46% 升到 54.35%，VisionZip 从 3.35% 升到 38.01%。恢复原位置后两者仍有差距，原因尚未分清。[位置对照与边界](experiments/E004-refcoco-position-mapping/REPORT.md)

复现口径也会改变分数。ScienceQA 中，仅将补边换为中心裁剪，本机准确率就下降 1.54 个百分点。DocVQA 的评分版本、RefCOCO 的划分与坐标更正见原始审计。[ScienceQA 配对结果](experiments/E005-scienceqa-preprocessing/REPORT.md) · [评分更正记录](experiments/E003-llava-baseline-comparison/BENCHMARK-AUDIT-GPU39.md)
