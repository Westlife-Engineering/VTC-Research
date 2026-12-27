# MB05、MB05b · 运行与局部审计

[报告](REPORT.md) · [事前设计](TREE.md) · [脚本与表义](../../rowlink/README.md)

gpu39 通过 ./run 独立登记，每项限 1800 秒，7B 双卡分片仅测质量，3B 单卡，汇总和审计用 CPU。每条回执含命令、父本、环境和源码快照。

| 任务 | 状态 | 墙钟秒 | 本地表数 |
|---|---|---:|---:|
| [MB05-pilot-3](../runs/20261227T062107Z-gpu39-d50b9fed0ba5449a84473d3be5198bf0.json) | passed | 28.97 | 0 |
| [MB05-score-3](../runs/20261227T062320Z-gpu39-7f629a23f9364cad92a4850734328318.json) | passed | 0.96 | 6 |
| [MB05-pilot-7](../runs/20261227T062355Z-gpu39-00835c0c788e4832a7350248a1f6c9a0.json) | passed | 64.44 | 0 |
| [MB05-compose-3](../runs/20261227T062433Z-gpu39-ed04feae22724af88c4933b0a26fc6b9.json) | passed | 0.93 | 2 |
| [MB05-score-7](../runs/20261227T062503Z-gpu39-3ffd4b2332504d5796b7c3b1851f9f72.json) | passed | 1.00 | 6 |
| [MB05-compose-7](../runs/20261227T062505Z-gpu39-f6c58526560e48a8a0f194c71ef6a936.json) | passed | 0.92 | 2 |
| [MB05-compress-7](../runs/20261227T062518Z-gpu39-8af25e96530a440abef44eab77a064ea.json) | passed | 300.85 | 0 |
| [MB05-expanded-score-7](../runs/20261227T063020Z-gpu39-05829e706f9245bb9f666bc91347eb95.json) | passed | 1.39 | 6 |
| [MB05-compress-3](../runs/20261227T063021Z-gpu39-5ab8bf8dc53449049b4503c9250213ad.json) | passed | 140.96 | 0 |
| [MB05-expanded-compose-7](../runs/20261227T063023Z-gpu39-df30361fb9534aa78dbea487d783b0a4.json) | passed | 1.43 | 2 |
| [MB05-expanded-check-7](../runs/20261227T063025Z-gpu39-478b3a7e196b4c129eff8fb5287ba8ea.json) | passed | 1.74 | 5 |
| [MB05-expanded-score-7-r1](../runs/20261227T063059Z-gpu39-bd257030bfb74f31bd9e832053699b22.json) | passed | 1.49 | 6 |
| [MB05-expanded-compose-7-r1](../runs/20261227T063102Z-gpu39-65bfe12d7ebc4269a410896db9ba7597.json) | passed | 1.41 | 2 |
| [MB05-expanded-check-7-r1](../runs/20261227T063104Z-gpu39-f7bbae35448f4aa09d3aac0b3740f9e4.json) | passed | 1.64 | 5 |
| [MB05-expanded-score-3](../runs/20261227T063243Z-gpu39-f9c848fc34f54143844774519f2f4bb8.json) | passed | 1.36 | 6 |
| [MB05-short-3](../runs/20261227T063244Z-gpu39-260ff1e93bb8424fa2c018195d6b0a41.json) | passed | 110.42 | 1 |
| [MB05-expanded-compose-3](../runs/20261227T063245Z-gpu39-279025c29c174cdaa7c1d3caff2b5f04.json) | passed | 1.33 | 2 |
| [MB05-expanded-check-3](../runs/20261227T063247Z-gpu39-26caf9826b6e45b992b664563a4ad324.json) | passed | 1.69 | 5 |
| [MB05-mask-3](../runs/20261227T063506Z-gpu39-0bc841a07e0b439499fc35f85e0686b8.json) | passed | 84.88 | 0 |
| [MB05-mask-7](../runs/20261227T063632Z-gpu39-73a8b41c7b6e461aab566fe9169068f3.json) | passed | 106.84 | 0 |
| [MB05-mask-3-check](../runs/20261227T063639Z-gpu39-f865afd5052e412b9eff131bace14c1c.json) | passed | 1.50 | 0 |
| [MB05-mask-score](../runs/20261227T063820Z-gpu39-4f63332f83f844d1964c3d6f1326c2b7.json) | passed | 2.35 | 5 |

- 两个模型的先导各六件，扩展各十二件中包括六件先导，逐项回归图像摘要、坐标、视觉内容、候选分、全词表首项及候选总概率。
- score 对同底图四图的像素变化和行反事实做精确断言。expanded-check 独立从原始问序复算定位、组合、词面和逐品统计，核对 score 与 compose 的主计数。逐题预测保存在对应事件文件 events.jsonl，3B 两臂短答见 generated.jsonl。
- 7B 扩展的头一轮 score 与 compose 取首项作为 full 摘要，但键名排序使首项是 both。CSV 始终有明确 arm 标签。r1 以原三项为父，按名称修正摘要后重算。所有 13 张重叠表两次 SHA-256 一致，初轮摘要不用。先导仅 full 一臂，不受影响。
- 本页生成时核对产物和分支源码快照 SHA-256。上列登记对应的本地表均为原始 CPU 或 GPU 汇总表的逐字复制。
