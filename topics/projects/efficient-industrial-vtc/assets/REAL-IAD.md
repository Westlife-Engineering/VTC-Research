# Real-IAD 1024² 访问核查

**2026-12-20 恢复。** 研究者提供了 1024² 图像与官方索引包。gpu41 [已逐项核验 31 个压缩包及实物分组](../experiments/E003-real-iad-scorer/results/DATA.md)，完成划分并启动 [E001](../experiments/E001-lightweight-routing/REAL-RUN.md)、[E002](../experiments/E002-defect-context/QUESTIONS.md)、[E003 S0](../experiments/E003-real-iad-scorer/S0-LOCK.md)。下列记录只反映此前的网络与资源状态。

## 首轮访问记录

2026-12-20 03:42–03:44 UTC+8 · gpu41 · Tier 3 · `local-measurement`（访问与本地文件核查）

官方入口指向 Hugging Face，发布卡列明研究用途与 CC BY-NC-SA 4.0。实验采用的发布修订为 `6713deac4c5fb286c2139b2d674258a25af5ddde`。官方项目页列出 1024² 图像及独立划分压缩包，官方示例说明图像按类别打包。服务器标准 Hugging Face 环境变量与本地令牌位置均未发现可用凭据，用户资产目录、运行目录与标准 HF 缓存中未发现所需数据。[官方项目页](https://realiad4ad.github.io/Real-IAD/#dataset-download) · [固定修订发布卡](https://huggingface.co/datasets/Real-IAD/Real-IAD/blob/6713deac4c5fb286c2139b2d674258a25af5ddde/README.md) · [官方示例](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/98c28ffbe95b380d17a3777d77219152368c19e9/README.md#11-download-the-decompress-the-dataset)

| 检查 | 实际结果 |
| --- | --- |
| Hugging Face 固定修订 [划分包](https://huggingface.co/datasets/Real-IAD/Real-IAD/resolve/6713deac4c5fb286c2139b2d674258a25af5ddde/realiad_jsons.zip) 与 [audiojack 图像包](https://huggingface.co/datasets/Real-IAD/Real-IAD/resolve/6713deac4c5fb286c2139b2d674258a25af5ddde/realiad_1024/audiojack.zip) | gpu41 两个 HEAD 均在 12 秒超时，无 HTTP 状态。固定版本目录 API 的 GET 也在 8 秒超时。 |
| [HF 镜像划分包](https://hf-mirror.com/datasets/Real-IAD/Real-IAD/resolve/6713deac4c5fb286c2139b2d674258a25af5ddde/realiad_jsons.zip) | gpu41 HEAD 返回 HTTP 403，`x-error-code: GatedRepo`。 |
| [ModelScope 同名仓库 API](https://www.modelscope.cn/api/v1/datasets/Real-IAD/Real-IAD) | gpu41 GET 返回 HTTP 404。网页入口返回 HTML，公开检索未核实该仓库有对应文件。 |
| [ADOPD-6K 固定修订](https://huggingface.co/datasets/withstaticTai/ADOPD-Dataset-6K/tree/aba89dde8ce22ab68c65867b7038b9ff101d4b03) | 发布卡展示衍生问答、图像、局部配对和框；未核实原始 Real-IAD 像素掩码、完整类别清单及全部实物对应。gpu41 的目录 API 在 8 秒超时。 |
| [Real-IAD-MVN 发布卡](https://huggingface.co/datasets/ggbond-sing/Real-IAD-MVN) | 发布卡列的是另一套 20 类、多视角法向量数据。gpu41 的目录 API 在 8 秒超时。 |

按本轮数据获取约定和用户指示，访问检查后搁置 Real-IAD。下载、图像与掩码核验、实物划分和诊断题单均未执行。E001 缺 Real-IAD 诊断题，E002 缺对应干预和封存复核样本，E003 缺 S0 训练与留出评测数据。资源状态为 `blocked`，上述 Real-IAD 环节的执行里程碑为 `not-run`。 [数据获取约定](../experiments/README.md#数据获取) · [共用评测协议](../experiments/MLLM-EVALUATION.md#2数据分工和隔离)
