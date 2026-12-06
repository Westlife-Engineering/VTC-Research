---
experiment_id: "E005"
topic_id: "fourier-backbone-landscape"
title: "ScienceQA-IMG 图像预处理诊断"
stage: "预处理诊断已验收"
finding: "中心裁剪降低本机 Vanilla 准确率，官方题面与解析器仍未消除论文余差。"
next_step: "取得历史环境后再复核余差。"
---

# E005 · ScienceQA-IMG 图像预处理诊断

在同一 2,017 题上比较 Vanilla 的补边和短边缩放后中心裁剪，并分别校验 eager、官方题面、解析器和 resize 约定。

[计划](PLAN.md) · [结果与验收](REPORT.md) · [协议变体证据](../E003-llava-baseline-comparison/diagnostics/records/scienceqa-protocol-variants.json)

## 启动入口

下列命令从实验目录查看调度参数。实际运行前按计划确认输入资产、固定环境和计算授权。准备脚本是 `diag_prepare_scienceqa.py`，入口沿用同一启动器。

```bash
PYTHON="$HOME/vtc-envs/fourier-llava/env/bin/python" bash ../E003-llava-baseline-comparison/diagnostics/launch.sh diag_run.py --help
```

早期实际命令与程序指纹可在[固定提交](https://github.com/Westlife-Engineering/VTC-Research/tree/ba82ee2aa486f528ab5eedb62bfd107304d85789/topics/fourier-backbone-landscape/experiments/other-algorithms-baselines/diagnostics)核对。当前启动器给共享代码提供 E002 的导入路径。
