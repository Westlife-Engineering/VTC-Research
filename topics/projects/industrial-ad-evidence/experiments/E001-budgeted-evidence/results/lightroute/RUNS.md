# RC · 运行索引

[分树](TREE.md) · [报告](REPORT.md) · [用例](../../tests/test_lightroute.py)

所有运行均在 gpu39 由 E001 的 `./run` 登记，使用 V03 的 a2.jsonl。双卡按层分片仅用于质量评估。运行记录内有完整命令、父链、实际选卡、源码快照、环境和原始产物路径。推理的 pred.jsonl 保存逐帧选区、首词、六词分数、视觉摘要和位置。评分的 detail.csv 按场景、光、问题和方案保留，均只在执行端。

|节点|回执|状态|时长 s|GPU h|
|---|---|---|---:|---:|
|RC00-native|[20261227T131705Z-gpu39-10505474db7d4d9abb359013af85f2a1](../runs/20261227T131705Z-gpu39-10505474db7d4d9abb359013af85f2a1.json)|passed|57.50|0.03194|
|RC00-score|[20261227T131815Z-gpu39-99a2de443c61459a8ebb5e1ba84ea586](../runs/20261227T131815Z-gpu39-99a2de443c61459a8ebb5e1ba84ea586.json)|passed|1.57|0.00000|
|RC01-route|[20261227T131830Z-gpu39-ac93130e430041599db993d6b2540433](../runs/20261227T131830Z-gpu39-ac93130e430041599db993d6b2540433.json)|passed|79.04|0.04391|
|RC01-tests|[20261227T131920Z-gpu39-fba8353e29114c6a92e4ac2711478265](../runs/20261227T131920Z-gpu39-fba8353e29114c6a92e4ac2711478265.json)|passed|6.03|0.00000|
|RC01-score|[20261227T131958Z-gpu39-3ee3d8fbf8074ff7969550091594d474](../runs/20261227T131958Z-gpu39-3ee3d8fbf8074ff7969550091594d474.json)|passed|7.09|0.00000|
|RC01-rest|[20261227T132021Z-gpu39-2dddf0a7a1814868aeb692b8d011c0f8](../runs/20261227T132021Z-gpu39-2dddf0a7a1814868aeb692b8d011c0f8.json)|passed|181.84|0.10102|
|RC01-factor-tests|[20261227T132105Z-gpu39-766a7921b47a436cae0e2f263d8312a9](../runs/20261227T132105Z-gpu39-766a7921b47a436cae0e2f263d8312a9.json)|passed|5.59|0.00000|
|RC01-all|[20261227T132323Z-gpu39-5862d0eef4214badafba353ab8403450](../runs/20261227T132323Z-gpu39-5862d0eef4214badafba353ab8403450.json)|passed|9.14|0.00000|
|RC01-rescore|[20261227T132347Z-gpu39-694a9c0c9e194e21b3ffaf901612be19](../runs/20261227T132347Z-gpu39-694a9c0c9e194e21b3ffaf901612be19.json)|passed|9.22|0.00000|

合计 9 个 Run，0.17688 GPU h。记录含登记及准备开销，仅作资源账。

|汇总表|行数|SHA256|
|---|---:|---|
|answers.csv|132|`8cc5ff0643d0939def2c976735b953a58a6889a83636257fb1038e11b9b1ba57`|
|changes.csv|135|`d9cddf2eeae8d91a882e574e584993c5fe123736f3adf3b1be8f9135aa65c07b`|
|factorial.csv|9|`e9c525cf17643cd623ae716971decea2c77202d21cc5a46080a24034b64127ea`|

最终表使用 RC01-rescore。RC01-all 的部分逐品覆盖率为空，补评分仅补 54 个空字段，其余已填值不变。RC01-tests 通过 3 项合成测试，加入交叉分解后的 RC01-factor-tests 通过 4 项。三个推理 Run 各在第一张图检查三题各臂单独前向，36 次首词与批内首词全部相同，六个候选词的原始分数最大绝对误差 .0234375。原生单独前向另与标准图文入口逐值相同。
