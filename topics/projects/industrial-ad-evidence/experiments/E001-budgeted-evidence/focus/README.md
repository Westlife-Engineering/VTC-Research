# R · 仅在边界件重读高清窗

[科学判断](../results/focus/REPORT.md) · [数值审计](../results/focus/PRECISION.md) · [分树](../results/focus/TREE.md) · [各次执行](../results/focus/RUNS.md)

## 复跑

在 E001 目录按 [Run 清单](../results/focus/RUNS.md) 中记录的完整命令执行。正式 GPU 调用都用公共 `./run`，逐件验明产品和角色，只读对应的开发清单。需要精确复现某次执行时取其仓外 `source` 快照。最终文件已做格式整理。离线测试入口为 `python -m unittest -v focus.test_focus`，用实验 Python 环境，八项覆盖所有入口单格、16 组窗口、旋转与键顺序、外部索引、模长标签、报警归因。

### 计时与调用

- [R15](shared_time.py) 使用 [R13](../results/runs/20261226T211639Z-gpu39-7244fc23191545b880656800e099abdd.json) 做首个父 Run。重放命令为 `./run --tag R15-repeat --manifest trainfit --split extra/trainfit/dev --parent 20261226T211639Z-gpu39-7244fc23191545b880656800e099abdd --parent 20261226T211753Z-gpu39-47165d6cf8654533b54b1c65456aa5e2 -- focus/shared_time.py measure`。同脚本还支持 `profile --products bottle_cap` 与 `probe --products bottle_cap`。R05 入口是 [runtime.py](runtime.py)，首个父为 R04。
- 在 `torch.inference_mode()` 下构造 `Shared(Engine(), product, r13_id)`。构造器读取拟合分数，重建正常库，并读入整套重放输出用于计时后核查。单次 `runner(pil_rgb, arm)` 只接收内存 RGB 和臂名，返回 Python 分数及是否追加。报警用 `score > runner.cut[arm]`。这是开发重放入口，生产封装应单独导出正常库、拟合参数和阈值。
- `stop`、`fixed`、`wide` 分别为 392 首读、固定 672、近边界整图升级。原位独立窗 `absolute` 和平均外部 `mean_true` 用同一完整 672 八参考库。单类 672 库以 FP32 存 8×576×4×1280 项，共 90 MiB。均值外部另存两个全局块的 FP16 键和值，共 22.5 MiB。计时重放进程同驻其他臂的数据，显存峰值不能当成任一独立策略的常驻成本。
- [time_report.py](time_report.py) 的两个父依次为质量和计时 Run。逐件核对两遍顺序、数值、调用及报警，将同件的两次耗时绑定重抽。
- 低层路径使用 [packed](../kernels/README.md) 选定内核和 [D12](../synth/blocked.py) 完整高清库。首读用 392 稠密缓存掩码，336 和 672 用等长分组。R13、R15 保留 672 原始旋转位置和全局层 K/V 原顺序。R01–09 探索期的局部旋转坐标从零开始，另列质量。

## 证据链

| 入口 | 文件与判断 |
| --- | --- |
| R01–04 | [首读选址](patches.py)、[全局层外部](context.py)、[评分](score.py)、[上下文审计](score_context.py)。先存逐件位置与输出后才读阳性掩码。 |
| R06–09 | [固定参考外部](frozen.py)、[整体参考库](unified.py)、[拟合删件](fixed_score.py)、[边界外扩](shared_score.py)。 |
| R10–14、18 | [逐块复现](precision.py)、[保留原位](faithful.py)、[重建核对](exact_score.py)、[翻转与修复](order_test.py)、[位置和报警](switch_score.py)、[连续模长](amplitude.py)。 |
| R16–17 | [低通和地址反例](contrast.py)、[配对审计](contrast_score.py)。 |
| R19–20 | [首读补外圈](exterior.py)、[阈值与分数分解](path_effect.py)。 |
