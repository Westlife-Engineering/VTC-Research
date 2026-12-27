# RK · 运行和复查

2026-12-27 · gpu39 · [结论](REPORT.md)。每条登记含命令、版本、父运行、实际设备、源码摘要和仓外证据路径。统一用 MMAD 固定双修订及校验清单。只使用 [OQ00](../runs/20261227T105010Z-gpu39-a1ed4a399ee2481e9b794966592a3ec0.json) 的已开图片和目录标注。7B 沿用[权重核验](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json)。

| 标签 | 完整登记 | 状态 | 秒 | GPU·h |
|---|---|---|---:|---:|
| RK00-terms | [20261227T134153Z-gpu39-2bf38b2264c14a63b26b3372d8bb0031](../runs/20261227T134153Z-gpu39-2bf38b2264c14a63b26b3372d8bb0031.json) | passed | 0.90 | 0.000000 |
| RK01-pilot3 | [20261227T134224Z-gpu39-4f9eee6765754ed891dee7e145371d34](../runs/20261227T134224Z-gpu39-4f9eee6765754ed891dee7e145371d34.json) | passed | 59.59 | 0.016552 |
| RK01-gradepilot | [20261227T134338Z-gpu39-b3dd870631f7485fb93208ac85d77e75](../runs/20261227T134338Z-gpu39-b3dd870631f7485fb93208ac85d77e75.json) | passed | 5.83 | 0.000000 |
| RK01-rest3 | [20261227T134356Z-gpu39-f3b5580ba3784258babd81e791d32260](../runs/20261227T134356Z-gpu39-f3b5580ba3784258babd81e791d32260.json) | passed | 100.08 | 0.027800 |
| RK02-rest7 | [20261227T134444Z-gpu39-aadd1f1fe4f94983b20033b8e4cd63eb](../runs/20261227T134444Z-gpu39-aadd1f1fe4f94983b20033b8e4cd63eb.json) | passed | 193.07 | 0.107260 |
| RK01-grade3 | [20261227T134550Z-gpu39-3b9ebc2e1a8344649ff834959b1acabe](../runs/20261227T134550Z-gpu39-3b9ebc2e1a8344649ff834959b1acabe.json) | passed | 6.08 | 0.000000 |
| RK02-grade7 | [20261227T134758Z-gpu39-9fb505de875347c18b1f352459c2bb6d](../runs/20261227T134758Z-gpu39-9fb505de875347c18b1f352459c2bb6d.json) | passed | 6.02 | 0.000000 |
| RK02-cross | [20261227T134758Z-gpu39-7eb9c4c20d9b486895dd6ebc5f32d86f](../runs/20261227T134758Z-gpu39-7eb9c4c20d9b486895dd6ebc5f32d86f.json) | passed | 6.40 | 0.000000 |

合计 0.151612 GPU·h。墙钟时间含装载与校验，仅记资源。单作业均低于 30 分钟。

每次推理的 answers.jsonl 是逐图生成与首步 A/B 分数，blind.json 是逐产品无图对照，summary.json 记录长度、位置检查、单读差、峰值显存等。对应 artifacts.json 含文件字节和 SHA-256。原件只在执行端，未作异盘备份。所有下列 CSV 均按原件哈希回读，3- 和 7- 仅为区分同名表。

- RK00-terms · [terms.csv](terms.csv)
- RK01-grade3 · [3-counts.csv](3-counts.csv) · [3-moves.csv](3-moves.csv) · [3-shared.csv](3-shared.csv) · [3-transfer.csv](3-transfer.csv) · [3-products.csv](3-products.csv) · [3-length.csv](3-length.csv)
- RK02-grade7 · [7-counts.csv](7-counts.csv) · [7-moves.csv](7-moves.csv) · [7-shared.csv](7-shared.csv) · [7-transfer.csv](7-transfer.csv) · [7-products.csv](7-products.csv) · [7-length.csv](7-length.csv)
- RK02-cross · [cross.csv](cross.csv) · [risk.csv](risk.csv) · [translation.csv](translation.csv) · [audit.csv](audit.csv)

3B 的 gradepilot 决定是否复测，grade3 按相同算法并列先导和余组。7B 只跑余组。cross 对齐两次余组预测并回读 3B 先导，运行[五项测试](../../tests/test_languageshift.py)。检查为作者自核，未做独立审阅。