# OL · 三图属性匹配

[分树](../results/matchref/TREE.md) · [报告](../results/matchref/REPORT.md) · [原始登记](../results/matchref/RUNS.md)

1. [设计](design.py)与[冻结](freeze.py)使用 OF00 票与原标注构造同一对参照、四张主图。两套复本只换参照图。
2. [双卡读出](read.py)复用三图位置构造、均值和独立预填组件。推理读资产表与组别票号，不读评分真值文件。
3. [回查](verify.py)核 OF01 视觉摘要，复用原单字段响应。[比较](measure.py)和[聚合](score.py)保留强制生成、参照顺序、主图切换、字母倾向、分差与外部读出。[测试](../tests/test_matchref.py)在计分运行内执行。
4. 各次实验通过实验根目录 ./run 登记。逐次命令见运行登记。score.py 当前版本在合并时多报事后正交分解。用原运行源码快照可复查每期。按 index.txt 由[导出脚本](export.py)复核来源、原件和首套表，再发布汇总。
