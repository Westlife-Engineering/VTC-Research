# DINOv2-S/14 开发链

[结果与口径](../results/multiscale/REPORT.md) · [运行索引](../results/overview/README.md) · [研究树](../TREE.md) · [调度及证据](../README.md)

仅使用已开放的开发集。以 E001 为工作目录，每次计算通过 `./run` 登记。准确版本、父项顺序、运行参数、输入划分和摘要以对应 Run 及其仓外 `config.json` 为准。复现历史运行应从其仓外 `source/` 读取当时脚本。重试保留失败父项，给新任务单独的标签。命令行参数中的视图顺序会影响热身与轮换。

## 从输入到实测

|步骤|入口|输出与检查|
|---|---|---|
|DINO1 资产与模型|[assets.py](assets.py)、[encoder.py](encoder.py)|锁定 facebook/dinov2-small 的 ed25f3a31f01632728cabb09d1542f84ab7b0056。无分类头或语言模型。|
|DINO2、3a 全图|[grid.py](grid.py)、[score.py](score.py)、[curve.py](curve.py)|每品八件正常参考，原始 patch 存为合并格行优先，每格四个位置。核工件与原图摘要、分数、层、支持范围。|
|DINO3b 端到端对照|[measure.py](measure.py)、[times.py](times.py)|与 7B 相同批次，四线程缩放，含取回。|
|DINO4、11 组合|[pairs.py](pairs.py)、[fixed.py](fixed.py)|完整打分与精确提前报警，标签盲配额置换，固定多层和双尺度对照。|
|DINO5 模拟和实算|[bounds.py](bounds.py)、[search.py](search.py)、[stream.py](stream.py)|从全库真值计算工作量，再基于同位小库给出上界并扩展查询，计上下界和回退开销。|
|DINO10 设备缩图|[service.py](service.py)、[paired_time.py](paired_time.py)|使用 [T6](../fastpixels/README.md) 的单次上传，固定、升级、全算和同量打乱。|
|DINO12a 逐件校验|[peaks.py](peaks.py)、[check_peaks.py](check_peaks.py)|复原原始 patch 的坐标，核 8 尺度、3 层、2 种读法。|
|DINO12b 质量、计时、审计|[view_quality.py](view_quality.py)、[views.py](views.py)、[view_audit.py](view_audit.py)|离线密集结果与实际 RGB 分开产生。重放核分、两位置、逐件调用、报警、热身、顺序与设备，输出同件差。|

DINO12b 的实际运行见 [首读及升级](../results/runs/20261226T232130Z-gpu39-83bce217331c4e3db56dd727d81ec182.json)、[完整图分](../results/runs/20261226T232237Z-gpu39-091b6da4cc6e47a0babebd1197e8137b.json)、[联合复核](../results/runs/20261226T232948Z-gpu39-db8273fd8bb54be2b9a95bb57689d928.json)。输入为原始 PIL RGB。CUDA 图只捕获特定边长的标准化和编码，不捕获查库、CPU 调用判断或返回。多层读出的峰位逐层保留，命中评价取最后实际请求视图的最深一层。

## 两个不同的停止条件

1. 读到 x 后，完整分的区间是 [x−r,x+r]，报警为严格超过 t。若 x−r>t 则报警，若 x+r≤t 则不报，否则请求第二读。若改动阈值，必须按该阈值重算触发。拟合用完整分。未请求时用首分代替完整分会改变排序，见 [DINO16](../thresholdless/band.py)。
2. 同视图内，最近距离在参考子集上的值不小于全库值。选择部分位置完成全库后，若第二峰距离严格大于余下上界和裕量之和，第一峰和允许范围内的第二峰都不会被未查位置改写。并列以规定顺序取。其余扩大为前 256 个位置，最后全查。浮点裕量是经验保护，必须回归。两峰相同不保证密集图其他点相同。

## 可交叉的诊断

[拟合与门槛](../results/normalshift/DINO14.md) · [相位与像素](../results/phasegrid/REPORT.md) · [热点定义](../results/peakspace/REPORT.md) · [真短序列](../results/spatialzoom/REPORT.md) · [跨尺度同位置](../mapfusion/pair.py) · [检索相关工作](../../../literature/exact-search.md)
