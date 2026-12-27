# OA · 双袋能否相互调剂

开发集 MMAD MVTec-LOCO，冻结二十四个双名螺丝袋。实际执行以[登记](../results/balanceqa/RUNS.md)的脚本快照和参数为准。

- [audit.py](audit.py) 只输出编号缩略图和匿名输入。每页四张，按行读取长螺丝、短螺丝、螺母、垫圈四个数字。固定摘要后 [freeze.py](freeze.py) 比对原始掩码名，按件分组。
- [design.py](design.py) 定义题目、数字记录、判读和调剂执行。视觉读取时只加载匿名输入和组员列表，不读取哪袋属于哪种数量。十二种纯文字库存为穷举，与图像输出分离。
- [read.py](read.py) 复用既有7B加载、视觉精度恢复、原始三轴位置、独立贪心生成及原生验证。仓外 `groups.jsonl` 保存模型回答与分数，`controls.json` 保存纯文字对照。
- [evaluate.py](evaluate.py) 和 [score.py](score.py) 在评判时关联实际计数，分别报告成分读出、可行性、动作执行和配组诊断。[测试](../tests/test_balanceqa.py) 覆盖原码、动作唯一性、配对、打平和语法。
- [export.py](export.py) 核来源、模型、环境、快照和产物摘要，只导出组表。[方案](../results/balanceqa/TREE.md)与[报告](../results/balanceqa/REPORT.md)保留失败尝试及解释边界。
