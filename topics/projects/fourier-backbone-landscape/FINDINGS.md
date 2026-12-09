# 经实测的主要发现

- Qwen 的源图统计、OCR/文档质量和单页延迟应结合读取。分段 prefill 的改善幅度与固定生成长度下端到端改善幅度不同。结果范围是 E001 的 Qwen2.5-VL-3B 比较与 RTX 4090 单页协议。[E001 结果](experiments/E001-qwen-fourier-reproduction/REPORT.md)
- LLaVA 跨方法成绩依赖实际任务口径。RefCOCO 标准 UNC val 的主表来自已有预测的 CPU 重评分，经成员筛选和逆补边还原。DocVQA 的多参考评分差异应通过相同预测和不同评分版本追溯。[E003 结果](experiments/E003-llava-baseline-comparison/REPORT.md)
- 在固定的 128 张图、955 条 RefCOCO 表达式上，让保留的视觉 token 取自身 patch 位置或 RPME 编号，带来的提升大于只在原范围内重排编号。VisionZip A1 的区间包含零。剩余的对比差距还混有选点、CLS 名额、特征及训练的影响。[E004 结果](experiments/E004-refcoco-position-mapping/REPORT.md)
- 在本轮 Vanilla ScienceQA-IMG 配对对照中，中心裁剪使准确率下降。相同样本上核对的注意力实现、题面和解析器只产生很小或零差异。历史软件栈的原因仍待验证。[E005 结果](experiments/E005-scienceqa-preprocessing/REPORT.md)
- **LLaVA 13B 复现了 F144 在场景文字问答的下降，异形文字的增益收至持平。** 576→144 时，场景问答在 7B 和 13B 均下降 8.0 pp（各净少答对 16/200 题），异形文字从 7B 的 +4.0 pp（净增 2/50 题）收至 13B 的 0.0 pp（1 道变对、1 道变错）。13B 原版异形文字为 42/50，距满分 8 题。单题即 2 pp。范围限于这两套官方发布系统和所测题类。[7B / 13B 对比表](experiments/E002-llava-fourier-budget-sweep/REPORT.md#7b--13b-质量对照) · [逐题证据与代表例](experiments/E006-llava-13b-ocrbench/REPORT.md)
- **全量 OCRBench 的下降集中在问答和信息抽取。** 13B 的 576→144 对照为 337→310 / 1,000，相对同规模原版下降 2.7 pp，7B 下降 2.1 pp。13B 的场景文字问答、文档问答和关键信息抽取合计净少答对 27 题，六类纯识别合计 165→165 / 300。该结果覆盖 OCRBench v1 test 和两套官方发布系统。[十类全量与逐题证据](experiments/E006-llava-13b-ocrbench/REPORT.md#ocrbench-v1-全量汇总)

[2026-12-06 完整数值与校准上下文](history/verified-measurements-2026-12-06.md) · [跨实验综合](reports/research-synthesis.md)
