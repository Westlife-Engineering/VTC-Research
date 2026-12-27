# DINO73 · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../headscale/README.md)

gpu39 上通过 ./run 独立登记。先导、分品提取和 672 补算用 GPU，各占一张，CPU 任务包括算例测试、原头复现、闭式拟合和计分。每条回执含执行命令、父本、环境和源码快照。每个原子限 1800 秒。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [DINO73a-probe](../runs/20261227T050714Z-gpu39-df97925147834146a9a81fea6e9c4113.json) | passed | 16.32 | 0 |
| [DINO73a-bottle_cap](../runs/20261227T050740Z-gpu39-7a4f533c50ef4ec6b7cf77f2d98328f6.json) | passed | 94.86 | 0 |
| [DINO73a-regression](../runs/20261227T050826Z-gpu39-2ac073cf506c40729b7c881c6176ed8b.json) | passed | 7.34 | 1 |
| [DINO73a-audiojack](../runs/20261227T050917Z-gpu39-af580bbe5f2449fe910ed384cf28d264.json) | passed | 95.61 | 0 |
| [DINO73a-tape](../runs/20261227T050953Z-gpu39-4939006fb83c4c7bb3156efba8ac60bf.json) | passed | 100.36 | 0 |
| [DINO73a-tests](../runs/20261227T051034Z-gpu39-5ff19ccc98284e13be73ffcc3ab2861f.json) | failed | 6.09 | 0 |
| [DINO73a-tests-r1](../runs/20261227T051049Z-gpu39-45c9c0ac16d04f23b20bc023bfa445db.json) | passed | 6.04 | 0 |
| [DINO73a-usb_adaptor](../runs/20261227T051055Z-gpu39-8083d65eba724bc49fb7c84801f2e482.json) | passed | 96.54 | 0 |
| [DINO73a-plastic_plug](../runs/20261227T051136Z-gpu39-dc92d87fffcd4c7fa0b255eea4b66205.json) | passed | 100.01 | 0 |
| [DINO73a-end_cap](../runs/20261227T051236Z-gpu39-eb5697dc1f7d4a3ca01b5f7a54fe1ecc.json) | passed | 97.27 | 0 |
| [DINO73a-fit](../runs/20261227T051415Z-gpu39-ba45ee3c4e8949a782b2724a6286758f.json) | passed | 16.15 | 3 |
| [DINO73a-score](../runs/20261227T051431Z-gpu39-10751ae84b3e4877bfa0dd549ac4ad6a.json) | passed | 20.70 | 5 |
| [DINO73a-audit](../runs/20261227T051453Z-gpu39-c313e02c4bfa4f50ba0e19ee4f7ad2d1.json) | failed | 9.44 | 0 |
| [DINO73a-audit-r1](../runs/20261227T051515Z-gpu39-687db8d6d06c4f408500b7abb1a9f76b.json) | passed | 9.68 | 3 |
| [DINO73b-replay](../runs/20261227T051651Z-gpu39-3a8540ce669b4ed8a7da46a469f61464.json) | passed | 66.78 | 1 |
| [DINO73b-cross](../runs/20261227T051804Z-gpu39-e712bdb372e743db97ab580ca67d0b84.json) | passed | 38.33 | 6 |

- 测试首次运行把点 (3, 3) 相对坐标 (3, 3) 所在格的格心误写为零位移。正确的格心为 (3.5, 3.5)，位移为 (−0.5, −0.5)。只修测试预期，重跑保留失败父本，四项算例全部通过。未改动训练、定位或计分。
- audit 首次在汇总写盘时，NumPy 计数类型不符合 JSON 规范。重跑保留失败父，仅转成 Python 整数。三张复核表与失败尝试的 SHA-256 一致，报告只采用通过登记的表。
- 先导只复核原始 T16 及首六个编辑。全量按品重放每个编辑的 RGB、支持位置和元数据。三条高图 B11 的 T16 每品 37872 项与旧档完全相同。[原头回归](regression.csv) 检查六品三路共 6660 个中心和 56 候选的顺序。
- 保存旧头和所有交叉头的权重、截距、原始峰、两峰量化位置及事后质量。闭式岭在一次线性求解内完成，固定数据顺序，无随机迭代状态。训练和应用均未更改上游文件。
- D73b 重提 672 共 8880 行，916860 个标量与旧缓存核准。两份回执对应 7 张 cross- 开头的表。
- 生成本页时核了所有登记的产物摘要、脚本快照和本地 CSV 的 SHA-256。
