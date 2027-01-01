# E003 题单、环境及历史曝光

2027-01-01，GPU41，Tier 3。以下均为本地核验。原始根目录为 `~/vtc-runs/lightweight-training/E003-few-shot-query-routing/`。原始图像、掩码、逐项摘要和全部运行日志仅留在执行端。

## 题单重建

旧运行缓存已不可用。以 [E001](https://github.com/Westlife-Engineering/VTC-Research/tree/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation) 的原制题、分层扩展和模板代码，在 [panels.py](../panels.py) 重建。原始制题墙钟 234.44 秒。下表为原始工件清单的 SHA-256，未把双支持直接送入 LLM。

| 题单 | 工件 | SHA-256 |
|---|---:|---|
| a2_stratified_3072 | 3,072 | `a1409ac7f8ff274676df7fdf3fd8017bf319c65a9e6288c78e57c17d1a54dee1` |
| dev1 | 192 | `688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc` |
| dev2 | 192 | `b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6` |
| train64 | 64 | `6dfe78189b1ec60b9c98d8b7b16e3c0a1cdb5f5b5ee17311b3dde917b9f1e240` |
| pilot48 | 48 | `777526b9e979850cd590e0d5bc96252f40c37f6c62680a881c0d1b86c438a267` |

前 3 份与 E001 原始记录一致。按 E001 规则重放 Full 训练序列，摘要为 `9addce1fef2ecdf27f403f636fc3c9588e25a48b9f47fb8183c3a25cfcd5a5db`。开发集各含 96 件可见、48 件正常和 48 件当前视角不可见。原始抽样分别检查过 7、6 个设计候选的掩码，因主象限不明确未入题单。未生成或读取 dev3、dev3b 与其他受保护角色清单，未使用 MMAD。两份开发题单都已用于 E001。

## 图像与角色

同一工件的所有视角和题目始终同组。检查 7,270 个文件及包含尺寸的 RGB 摘要，各自均有 7,270 个唯一值。同产品异工件共 1,100,842 对，33 对进入近重复复审。精查最小 RMSE 为 2.173/255，未达到 ≤1.5/255 的合并条件。规则和逐对结果见 `data-prep/near-screen.json`、`near-review.json`。

- LLM 单 A 清单与独立选格清单按工件和机位连接。seed 42 与 2027 各自的 A+B 均可原序扩为四张，两份开发集各覆盖 192/192 件，无须剔除产品。四张参考始终只增加检索曝光。
- 换支持种子后，两份开发集各 176 件的 A 发生变化。两套 A+B 互不重叠的分别是 136、139 件。种子比较以各自支持组内差值为准。
- E002 报告的历史发现池有 2,340 对。确认或约束复原 2,271 对，其中 540 对有精确摘要重放，1,480 对为按产品有界复原。另 69 对缺少历史质检剔除链，包含 19 对 bottle_cap、12 对 button_battery、11 对 end_cap、27 对 terminalblock。
- 由历史配对的产品及一正常一异常的条件约束，A2 训练查询对历史发现池的交集在 766–896 件，训练参考在 13–19 件。另有 4 件训练查询曾充当历史参考。dev1、dev2、pilot48 的查询及参考与该历史发现池交集均为 0。历史界限见 `data-prep/e002-exposure-bounds.json`，不将训练数据解释为未见过的样本。
- 初版只计划让 R3 使用训练掩码。增量实验中，额外监督还包括 [R4 残差路由](../residual_router.py)和[类型辅助头](../type_losses.py)的三组池化。三组均据训练掩码判断选区是否命中，未命中时不加该辅助损失。命中时分别取全部入选格、与命中格等量的随机格或实际命中格。其他类型损失按问题回答计算。训练路径分开记账。
- 开发掩码清单各 96 个可见工件。评分后用于覆盖与分层诊断。标签参与的反事实方向和选区分析仅在开发诊断中进行，不能作为候选部署。模型答题时不输入缺陷掩码。

## 复核与定位

| 原始根目录下的文件 | 作用 | SHA-256 |
|---|---|---|
| data-prep/cpu-data-receipt.json | 命令、时长和输入证据 | `d775003febd46e07923a0ab67a120b2334979aa04d713c7e5a41a5b301244d2d` |
| data-prep/manifest-lock.json | 派生清单和两套参考 | `870fd0a33e89fe70e933d6e49ede7c8809351926bf7bf04985c3d6d8d792c082` |
| data-prep/mask-lock.json | 掩码角色锁 | `a1e1fd342204ed40be62867b655665c598ba16bbcc6d4c054549ab0751182dac` |
| provenance/model.json | 模型文件含五个权重分片 | `d5ae6d047eb43b626580d2cf82cfdd9ac681711b8f00a7e3ec7d37bf20abfcb9` |
| provenance/pip-freeze.txt | 实际环境 | `eeaba959fe56e30c4abdb4bbd8db245087e20cda47df45c6392eeecf75f16f14` |

Real-IAD `6713deac4c5fb286c2139b2d674258a25af5ddde`，Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，PyTorch 2.4.1+cu121，Transformers 4.49.0，BF16 SDPA。训练及 dev1 缓存 4,218 个视角。重新从磁盘核对键、张量形状、BF16 精度与内容，H16 和原生 merger 合计 18,797,297,664 字节。分片顺序的张量联合摘要为 `e2fd309edd0cf3a15155c291250bce6f44999e365b1f262dec67ed135444d91a`，记录见 `scores/feature-verification.json`。

首次 CPU 回执汇编使用系统 Python 3.8，因不支持字典合并运算退出。保留 `data-prep/cpu-receipt-initial-failure.json`，用固定环境重新汇编，未修改题单。工程入口见 [RUNBOOK](../RUNBOOK.md)。

## 支持重叠和四参考预热

按每件查询的同机位正常工件 ID 分别取前 1、2、4 个，与第二套支持求交集。下表仅统计交集为空的件数。全量也保留，不按成绩挑支持。按工件和按同机位视图核对，逐件交集大小一致。

| 开发题单 | 1 件参考 | 2 件参考 | 4 件参考 |
|---|---|---|---|
| dev1，可见 / 正常 / 不可见 | 88 / 44 / 44 | 68 / 34 / 34 | 48 / 24 / 24 |
| dev2，可见 / 正常 / 不可见 | 88 / 44 / 44 | 68 / 34 / 37 | 48 / 24 / 26 |

仅在四参考计时需要额外预热图。[warm_refs.py](../warm_refs.py) 对原 16 个 train64 预热工件保留查询和 A、B，在 13 类中补 26 件正常参考，实际用图 32 张。对可恢复的 E002 历史记录作排除，未恢复的配对按原正常发现候选池保守排除。近重复检查 39,405 对，最小 RMSE 4.403/255，未触发 ≤3/255 复审。未改变训练池或正式开发参考。

- `manifests/train64-4shot-warmup.jsonl` 的 SHA-256 为 `6389e6e781ef26fefec24811010ba7e4d10f6fe948cce4bd76717efac90672e2`。
- `data-prep/warmup4-lock.json` 的 SHA-256 为 `58aea39ca31b2e560eb004f5b4e8e42af9e49d349f9324f5da37d7a828c856da`。
