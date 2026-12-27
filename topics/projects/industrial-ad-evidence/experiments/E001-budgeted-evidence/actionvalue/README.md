# DINO39 · 分离报警和报告位置的追加收益

[计划与分树](../results/actionvalue/TREE.md) · [报告](../results/actionvalue/REPORT.md) · [运行登记](../results/actionvalue/RUNS.md)

在实验根目录使用 `./run`。每个登记都有完整的 `command`、模型、父顺序和仓外产物路径。沿用 DINOv2-S/14 固定版本、六品开发、extra8 库、trainfit16 标尺和原有 fit 正常编辑底图。禁止用预留数据或独立校准。位置和动作只用图像与模型输出，真实标注仅读取到事后评分链。运行树包含两个失败父和对应修正。原子墙钟上限 1,800 秒。

| 入口和资源 | 用途与输出 |
| --- | --- |
| [replay.py](replay.py) CPU | 对 D36 和 DOSE 的逐件候选复放。重算标注覆盖，`events.csv` 含全部 506 件×7 个动作方案的判决、资格、可见量和结果。 |
| [opportunity.py](opportunity.py) CPU | 同品定额和并列分数期望。真值上限、粗分组与精确分布在不同表中。 |
| [collect.py](collect.py) GPU | 参数为单个产品名，检查原合成图 RGB 哈希、首读特征和 16 张正常高图。六个独立 `extra.npz`。 |
| [signals.py](signals.py) 与 [train.py](train.py) CPU | 留品并隔离底图和模板，生成动作监督。每品四组 VH 与岭回归权重、预测和轮次账本。动作训练不读取 `events.csv`。 |
| [score.py](score.py) CPU | 真实早报动作转移。D36f 同卡计时时间按件拼接。早期 `synthetic.csv` 仅保留为分轮排序对照。 |
| [verify.py](verify.py) CPU | 重放训练检查点，单件平均合成预测，核实际转移和组内等额分布。合成应看 `unique.csv`。 |
| [cross.py](cross.py) CPU | 36 名额逐品等量，固定报告形状判据交叉起止形状和面积。包含 C16d 整数坐标复验。 |

表中 `gain` 是微小过半件数净增，`delta` 为微小覆盖比例的总变化，`all_gain` 和 `all_delta` 为全部异常的过半净增。估计六品总体的覆盖变化时除以 213。合成的两次 VH 预测共享同一改动，不能当两件。位移与动作模型可从训练登记的 `<product>.weights.npz` 逐轮读取，部署候选不会使用评分 CSV。

## 单件计时与复核

- [serve.py](serve.py) 继承 [D36j](../depthbudget/early.py) 的 EarlyReport。借助同一件内的 hook 提前算出 mix，判断是否补第 11 层。若无需补，直接复用该位置。用 finally 释放当前件状态。只有 `drawAxis11` 允许传入离线重派标记，`axis11` 仅根据本件两点距离判断。
- [audit.py](audit.py) 与 [strata.py](strata.py) 使用 D36j 的同一事件核对协议。逐件重新构造覆盖和有序像素摘要，与 D36j 原登记中共同七臂逐件比较。每件正反两次只贡献一个质量样本。统计里的 `calls` 仅指第二次观测，固定整图为零。`m14` 仅表示开发正常抽样阈值的事后敏感性。

[union.py](union.py) 是查看 c 的四组分解后才提出的组合。它复用原单件服务与核对入口，先查原位距离，短路升高清，剩余早报再查换点间距。[prefixes.py](prefixes.py) 用固定的既有坐标复核各面积和等额秩对照。运行 d 的 `audit.py` 时第三个父必须给 c 的复核登记，以逐件校验共同的六臂。
