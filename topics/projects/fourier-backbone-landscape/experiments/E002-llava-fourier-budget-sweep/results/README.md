# E002 运行证据

五臂记录覆盖校准、OCRBench、DocVQA、正式效率、同卡 ScienceQA 题面对照及 RefCOCO。RefCOCO 按臂登记 36 个分块的汇总，分块和重试的原始入口保存在 archive 对应的 `refcoco-val-v1/` 中。诊断使用的 E002 Vanilla 与 F144 锚点由 E003/E004 父 Run 引用。

`E002-evidence.tar.gz` 位于 gpu39 持久证据目录，保留 `fourier-llava/` 下的原路径。逐次命令、状态及输出通过归档中的 `done.json`、`command.txt` 和已验收尝试路径定位。 [归档回读方法](../../E003-llava-baseline-comparison/results/README.md) · [正式运行报告](../RUN-REPORT-GPU39.md)

