# MF00 · MMAD 同图多问与框的交集

2026-12-27 · gpu39 · local-measurement。使用本机已验证资产，未改写数据集。只作开发探针，不主张新留出或复现正式榜单。解释为 workspace-inference。[资产复核](../runs/20261227T061705Z-gpu39-0c8815ea7e0444be8badb65165573013.json) · [固定面板](../runs/20261227T061910Z-gpu39-df2e9eb64e3245568fc3ca8894726907.json) · [静态检查](../../multitask/release.py) · [抽样](../../multitask/panel.py)

## 版本和口径

- [MMAD 数据](https://huggingface.co/datasets/jiang-cc/MMAD/tree/13e5c0e403fb9c9a09babfab20027bc03736fb97)与[修订版源码](https://github.com/jam-cc/MMAD/tree/49db95b39b49acd344c7b915d0b422b09d303102)，沿用[历史七任务实现](../../../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/mmad/README.md)和[历史 E009](../../../../../fourier-backbone-landscape/experiments/E009-industrial-ad/mmad/data.py)的原始题序、首个随机正常参考、原选项顺序与题号。数据位于 `/home/zengzx/vtc-assets/datasets/industrial/MMAD`，只读清单为 `.verification/manifest.jsonl`。SHA-256 为 `7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b`，与历史题单相同。此次机器的盘点和资产报告摘要与历史记录分别保存。跨项目已有接触。
- 独立从 `mmad.json` 核全部 39,670 条问答、图号、题号、选项、答案、引用的查询和参考文件元数据。原始 DS-MVTec 与 MVTec-AD 保留不同路径，统计合并。物体结构与细节并入物体分析。图像类别取路径，答案仍取原题。保留 69 图没有异常判断题、4 题答案和路径状态冲突的事实。没有重下压缩包。入选图及其参考另核原始图像字节并解码。
- `mmad_bbox.json` 与对应元数据、构建器和评估脚本逐项核 [来源摘要](../../multitask/release.py)。5,076 张路径异常图逐一对齐，共 10,450 个连通区域框，原图像素坐标，右下边界不含。其中 14 张含全幅框。框面积与像素掩码面积分开。MMAD-BBox 元数据的默认参考是首个相似模板，与本题单首个随机参考只有 23 张同名。用框给多选题分层，不等同于运行框生成评测。

## 哪些问题真的能放在一起

[分源与框](../overview/MF00-population.csv) · [任务交集](../overview/MF00-pairs.csv) · [组合](../overview/MF00-tasksets.csv) · [原始题数](../overview/MF00-questions.csv)

| 问题 | 共享查询图 |
| --- | ---: |
| 缺陷分类与定位 | 4,490 |
| 缺陷定位与描述 | 4,512 |
| 异常判断、缺陷分类、定位、描述、分析齐全 | 4,077 |
| 异常判断、物体分类和物体分析齐全 | 3,115 |
| 缺陷定位与物体分析 | 0 |

同一张图可有多道物体分析题。同图问题必须整体分组，不将题数当成独立工件数。表中 `groups` 对 GoodsAD 按路径目录和图号前缀进一步归组，不能据此断言物理工件身份。

## 开发面板

[重合](../overview/MF00b-overlap.csv) · [抽样构成](../overview/MF00b-cohort.csv)。8,366 个查询字节摘要互异。两张 GoodsAD 正常查询分别又以另一条路径出现在两张不同异常图的参考中，字节和 RGB 解码均相同。无查询与自身参考相同。此次开发抽样移除上述四个端点，不修改公开题单或既有评测。

每个来源取五问齐的异常 24 张、三类问题齐的正常 12 张。种子 `MF01.v1/20261227` 与相对路径做 SHA-256 排序，品类间轮取。抽样时按 GoodsAD 品类与文件名前缀去重，查询和第一参考摘要全不重用。总计 144 张、712 道题。每源前 4 异 2 正共 24 张作先导，其余 120 张按相同配置延伸。面板 ID 保留在仓外 `panel.jsonl`，摘要 `2f1e83b47df3306efdeac8037707477ae26ee843524a032000757406b9473d57`。不按模型答案、框大小筛图。该构成不能代表七项正式分布。
