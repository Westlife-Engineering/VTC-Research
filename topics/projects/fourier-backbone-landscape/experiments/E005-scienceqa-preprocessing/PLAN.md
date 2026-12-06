# E005 · ScienceQA-IMG 预处理计划

固定 Vanilla 权重、2,017 道题和评分口径，比较补边与按 2023 年图像路径缩放后中心裁剪。以单独配对比较核查 eager、官方题面、解析器和 resize 变体，保留变更实际覆盖的子样本数。

验收以题和输入的对齐为前提，同时报告准确率和错转对、对转错。历史参照的对齐范围按原审计记录。

[执行时的共同计划](../E003-llava-baseline-comparison/DIAGNOSTICS-PLAN-GPU39.md) · [共享诊断启动入口](../E003-llava-baseline-comparison/diagnostics/launch.sh)
