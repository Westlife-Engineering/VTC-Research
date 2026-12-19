# E006 · Efficiency　在线视觉路由效率补测

[报告](REPORT.md) · [数据索引](results/README.md) · [补充表](results/DETAILS.md) · [执行与复验](RUNBOOK.md) · [冻结计划](PLAN.md) · [E006 入口](../README.md)

**P61-160510 的判分中位数增加 11.8%。** 在 gpu41 的 RTX 3090 上，用 Qwen2.5-VL-7B 处理 672×672 单图。每个候选把语言模型入口的视觉行从 576 压到 192，同卡重测各自的完整输入。主策略从内存图像到 Yes/No 分数可用的中位耗时从 423.2 增至 473.1 ms。[独立分段测量](results/ledger.csv)显示，平均额外路由 128.6 ms，语言侧节省 68.0 ms。速度优先选完整输入。若愿意为已见样本上的检出收益付出额外时间，可看[短前缀 P61-36231 的质量与效率](results/quality_speed.csv)。

[20 个配对](results/coverage.csv)均已尝试，18 个合格，包含 6,400 次正式请求和 1,080 次预热。P53-72463 自然主测及 P24b 固定 1 ID 各尝试三次，均未通过设备健康检查，结果留空。两种 P61 和全部分段测量均合格。

## 只用仓库核对结果

在仓库根目录用 Python 3.10 及以上版本运行下列命令。仅依赖标准库，无需 GPU。

```bash
python3 -B topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/tools/verify_archive.py
```

[校验程序](tools/verify_archive.py)核对冻结计划、[29 个源码与测试文件](results/source.csv)、[登记的 39 份结果](results/execution.json)及配对筛选记录，再从 CSV 重建报告表格与补充表。随仓结果包括 35 个 CSV、2 个 JSON、2 张图和说明文档。[证据索引](results/evidence.csv)登记了 415 个原件的路径、大小和 SHA-256。原始数据、模型、逐请求记录、性能轨迹、完整日志及编译产物留在 gpu41。核实原件或独立复算需要[执行机环境](RUNBOOK.md)。

执行记录中的分支和 HEAD 对应测速时的原工作树。实验使用提交 `e94e38c` 中的计划，发布时保留其原文，并更新阅读入口。[E004 计时依据](../../E004-deployment-cost/MEASUREMENT.md)与[E006 路由方法](../extension/REPORT.md)分别说明测量边界和策略来源。
