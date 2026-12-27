# DINO30 · 跨尺度共用一件参考

[主结果](../results/jointref/REPORT.md) · [分树](../results/jointref/TREE.md) · [运行入口](../results/jointref/RUNS.md)

仅使用 DINO29b 的 DINOv2-S/14 第 12 块逐参考距离。每次执行从实验根目录使用 `./run`，登记里的完整命令固定了模型版本、pool 清单、开发角色、父依赖、CPU 与输出路径。各步骤从父登记中的证据读取，输入与输出随运行快照留存。

1. [measure.py](measure.py) 依次接收低图、784、DINO28d-absorb 的父登记。调用 [cube](../witnesses/expanded.py) 检查两个尺度的查询及参考顺序。参数 primary 使用前 8 件与全 64 件，rotate 遍历非零循环平移，groups 仅使用余下 56 件，按固定清单顺序每 8 件一组。每个产品存一份 JSON 和 NPZ。键名前缀 `start_stop` 为从零计的左闭右开库区间，后接方法名与 raw 图分或 ix 双峰栅格号。
2. [match.py](match.py) 在 56×56 的每一个位置合并两套距离。高图格心在低图的落点逐轴为 `((2*i+1)*m)//112`，m 为 20 或 28，格号从零计。逐格共用参考仅约束工件身份，同件内的两路匹配格可不同，两峰也可用不同工件。wrong 用高图参考序号加 k 后模库大小。原始分支逐格用 FP32，尺度标准化和两峰均值用 FP64。低图 [g2](../peakspace/peaks.py) 在固定 2×2 块中取最大，再取分最高两块的赢家。高图 far32 先取全局峰，再取原图中心距离严格超过 32 像素的最强剩余格。
3. [evaluate.py](evaluate.py) 接两个尺度的预测父，在峰位锁定后读取微小标注和评价正常标签。各库各臂用同品 16 件 trainfit 单独拟合。使用 [summarize](../smalltower/pairs.py)、[mask_cells](../evidence/verify.py)、[split](../witnesses/path.py) 固定分母和拆分。by 为逐品，macro 为六品，计数合计，其余取等权均值。diff、up、down、gained、lost 和峰位变化等在这两张表里统一对照原始 free。逐图原分差只在同单位时可解释。low 和高图格号不共用，low 未算峰位变化。late 与 late_z 使用高清分支峰位，定位未利用低图峰位。
4. [check.py](check.py) 接 primary、rotate、groups 三份评分父，核对所共有的每件原分和峰位，给出错配、换组、按品、原位和重选分解。same_min 表示格上两种最优成本相等，不能由此判断并列时的参考序号。
5. [correction.py](correction.py) 按首图尺度分别接 primary 和 groups 的预测父，再读上游距离。fixed 标记保持自由分支的两峰，z 分支保持自由标准化的两峰。逐项复核四个共享分支的原分和位置，并检查固定峰正反分相加为两倍自由分，绝对误差不超过 1e−14。再运行 evaluate 和 [stability.py](stability.py)。后者的 baseline 列写明采用 free 或 free_z，replacement 在七个等宽互斥组间取均值，loo_low 与 loo_high 逐品剔除后重算。
6. [单元测试](../tests/test_jointref.py) 用人工小数组检查整数倍率、反转、穷举循环和同图恒等。可从实验目录执行 `python -m unittest discover -s tests -p test_jointref.py`。

每次都已使用两张完整图的逐参考距离，研究的是固定表示下的评分规则。若重做在线计算，还须为双图编码和全部匹配付费。此次计时仅用于审计分析作业。
