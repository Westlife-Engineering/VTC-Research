# PR · 实验登记

[设计与决定](TREE.md) · [报告](REPORT.md) · [压缩和生成](../../codifference/read.py) · [计分](../../codifference/score.py) · [改码前后](../../codifference/edges.py) · [测试](../../tests/test_codifference.py)

2026-12-27，gpu39，Tier 3 开发。命令、父记录、环境、硬件与仓外工件路径见每行的登记，生成和评分脚本均由调度器独立快照。Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde，trainfit。Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5。仅质量评测，无速度结论。

| 原子 | 状态 | 墙钟秒 | 内容 |
|---|---|---:|---|
| [PR00-design](../runs/20261227T124320Z-gpu39-5a299ce1499e4aba83ef1c2fc887c085.json) | passed | 5.27 | CPU 核背景、换字区域、字体。panel.jsonl 固定六组、12 张原图、72 个输入对。 |
| [PR01-pair7](../runs/20261227T124404Z-gpu39-36447871424047faae5763f5bf882e9b.json) | passed | 327.44 | 5、7 两张 RTX 2080 Ti，72 对 × 7 臂 × 8 问。 |
| [PR01-score7](../runs/20261227T124932Z-gpu39-4e6f87ec7c804665bb130f7a88f88778.json) | passed | 6.53 | CPU 四项测试、逐项审查和汇总。 |

PR00 从 [NK00](../runs/20261227T080520Z-gpu39-47bd55a57d524bfdb9ae19a7f17555d2.json) 的六张底图和 24 号码牌重建。逐产品按 trainfit 固定次序 [2,3) 和 [3,4) 取图，核验组、背景摘要、同码是否保持相同的码牌像素、单格改字的变化区域。[设计脚本](../../codifference/design.py) 以最初码对生成 72 图，每品样品固定为其中一张，12 次复用。

PR01 读取 [7B 资产登记](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json) 及 [NT01-panel7](../runs/20261227T090003Z-gpu39-33654050b9af4ec39765b916b0ba1b2d.json) 的八问模板、位置、分组和候选 token。使用同一 [Sharded](../../contrast/language.py)，Torch 2.5.1+cu118、Transformers 4.51.3，FP16、SDPA、seed 42，逐图视觉编码。第一张卡放视觉塔、输入嵌入与语言层 0–11，第二张卡放 12–27 与输出。每对每臂独立构造八问。四判断和四抄录分组，F 每批 4 问，M/C/I 和 A/X/P 各三臂并批 12 问。各序列独立使用贪心生成，最多 8 token 含终止符。qa.jsonl 留存图像和入口摘要、所选角号、各块每角投影平方距离、预测、生成 token 与首词候选分数，summary.json 为分卡、批次、调用、模板、位置和对照。主判断与抄录均按独立生成结果，未把某次抄录提供给另一次判断。

评分的 pairs.csv 为每对，checks.csv 为每道判断，edges.csv 为每条边及正反问，location.csv 为仅左侧不同与仅右侧不同的交换比较，distances.csv 为改动处的视觉诊断，replay.csv 与 NT01 原生及均值复核。groups.csv、effects.csv 为导出汇总。tests/test_codifference.py 检查同角取法、固定坐标、几何错配、理想与误判案例、双向问题、抄码和已知距离变化。

核验结果（local-measurement）。主生成 432 批、4,032 份回答、14,107 个生成 token，未触发长度上限。另有原生重放一次。首对抽每臂一判断和一抄录，并批和单序列首词 14/14 相同，Yes/No 候选首词分数最大绝对差 .0234375。原生双图同批编码重放与模型直接输入的末位输出完全相同，贪心序列也一致。双图同批与逐图编码存在数值差，视觉和末位输出最大绝对差分别为 .88671875、.1015625。采用统一逐图编码。与 NT01 同图同码子集逐项核验，原生和均值生成 token 序列分别 192/192 一致，首词候选最大绝对差为 0、.046875。均值批宽由 4 改为 12。温度警告对应关闭采样的贪心生成。导出表和评分源文件已逐字节核对。
