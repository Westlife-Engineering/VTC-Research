---
experiment_id: "E004"
topic_id: "fourier-backbone-landscape"
title: "RefCOCO 位置映射诊断"
stage: "冻结子集诊断已验收"
finding: "恢复原位置提高了 CDPruner 和 VisionZip 在冻结子集上的定位准确率。"
next_step: "待决定是否扩大样本并检验选点差异。"
---

# E004 · RefCOCO 位置映射诊断

对固定输入、权重、样本、选择和特征的对照，检验位置编号及关联的文本/解码步编号对定位能力的影响。A1 单独干预 VisionZip 上下文特征。

[计划](PLAN.md) · [结果与验收](REPORT.md) · [冻结样本](../E003-llava-baseline-comparison/diagnostics/records/refcoco-sample.json)

## 启动入口

下列命令从实验目录查看调度参数。实际运行前按计划确认输入资产、固定环境和计算授权。准备脚本是 `diag_prepare_refcoco.py`，入口沿用同一启动器。

```bash
PYTHON="$HOME/vtc-envs/fourier-llava/env/bin/python" bash ../E003-llava-baseline-comparison/diagnostics/launch.sh diag_run.py --help
```

早期实际命令与程序指纹可在[固定提交](https://github.com/Westlife-Engineering/VTC-Research/tree/ba82ee2aa486f528ab5eedb62bfd107304d85789/topics/fourier-backbone-landscape/experiments/other-algorithms-baselines/diagnostics)核对。当前启动器给共享代码提供 E002 的导入路径。
