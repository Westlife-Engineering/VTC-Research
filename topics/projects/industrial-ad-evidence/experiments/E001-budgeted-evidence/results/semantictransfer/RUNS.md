# OS03 · 运行与重放

[分支决策](TREE.md) · [实验报告](REPORT.md) · [启动器](../../dispatch.py)

Tier 3，gpu39。每行 Run 的 `command` 是在 E001 下的完整复跑命令。仓外根目录为 `~/vtc-runs/industrial-ad-evidence/E001-budgeted-evidence/runs/<run_id>/`，原代码和指纹见 `source/` 与 `source.json`，设备、时限与环境见 `config.json`，产物校验见 `artifacts.json`。同盘可读，未核对独立介质。重新生成时下游 `--parent` 按原次序替换为新 ID，评分的三个前置父项和推理相同，再按先导、余 0、余 1 接预测。OS03-grade 另接 OS01-grade 和 OS02 的 LLaVA 先导预测。复核原表只需按重放 Run 原命令执行，保留原表为父项。

## 冻结输入

| 证据 | 用法 |
|---|---|
| [OQ00-manual](../runs/20261227T105010Z-gpu39-a1ed4a399ee2481e9b794966592a3ec0.json) | 96 图、术语和拆分。评分时按原始 MMAD 资产重建标签 |
| [OS01-layout](../runs/20261227T110223Z-gpu39-1f0c65bc06e54587af8733b1e19c2aa1.json) | 只使用每图分区及配对所需字段。按票号、内容哈希、品类和拆分核对 |
| [7B 原生复核](../runs/20261226T210445Z-gpu39-51237319774a4706bd7646469b9eb177.json) | 沿用 OQ01 的权重来源，校验分层设备和精度 |
| [OS01-grade](../runs/20261227T110444Z-gpu39-f5c8eb811af549aca736838584ff4784.json) · [OS01a-exchange](../runs/20261227T111025Z-gpu39-ff1f832b9cff44fd9d23fb9497cdda11.json) | 立项线索。完整框并集覆盖和同品换件 |
| [OS02 先导](../runs/20261227T110855Z-gpu39-995a3912eaa443cfb31d0b50d04e5471.json) | 同图同布局的 LLaVA 术语基准，评分才使用。原版 `liuhaotian/llava-v1.5-7b@4481d270cc22fd5c4d1bb5df129622006ccd9234` |

MMAD 记录锁定 `jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97` 与 `jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102`。摘要与几何检查见 [release.py](../../multitask/release.py)，手册与 OQ 拆分见 [panel.py](../../handbook/panel.py)。CLIP 来源为 `openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。问答模型为 `Qwen/Qwen2.5-VL-7B-Instruct@cc594898137f460bfe9f0759e9844b3ce807cfb5`，Transformers 4.51.3，Torch 2.5.1+cu118，FP16 SDPA。两张 RTX 2080 Ti 按层切分，语言块 0–11 在第一张卡，12–27 在第二张卡。运行记录中计入启动、核验和批量问答，不能用于推断延迟。

## 本分支记录

| Run | 结果 | 秒 | GPU·h |
|---|---|---:|---:|
| [OS03-pilot](../runs/20261227T111238Z-gpu39-420040b5a2d346e29d3be8c62d47dcca.json) | passed | 153.08 | 0.08505 |
| [OS03-unit](../runs/20261227T111425Z-gpu39-942a637bd5784b6087983f7d26141dea.json) | failed | 5.62 | 0.00000 |
| [OS03-unit2](../runs/20261227T111437Z-gpu39-38bc1c93e66442758cd5cef43eb21912.json) | passed | 5.93 | 0.00000 |
| [OS03-check](../runs/20261227T111515Z-gpu39-eaab8f4bb9464b2083038f87ab10f17a.json) | passed | 6.50 | 0.00000 |
| [OS03-rest0](../runs/20261227T111536Z-gpu39-47e67f07c61c4f12bc5118f92b3ead77.json) | passed | 152.03 | 0.08446 |
| [OS03-rest1](../runs/20261227T111536Z-gpu39-e903cacdde1e4fddb0856f1d5a9f5544.json) | passed | 151.11 | 0.08395 |
| [OS03-grade](../runs/20261227T111810Z-gpu39-f305306a896e4ad6a530bcc16fbaea14.json) | passed | 8.89 | 0.00000 |
| [OS03-replay](../runs/20261227T111826Z-gpu39-83ebbe99ed864f92ab420e8a10c47103.json) | passed | 9.50 | 0.00000 |

首次单测为所有缺陷构造了同句手册，违反 OQ 的不同题面检查。修正模拟条目后四项通过，真实输入未改。OS03-check 用先导快照，OS03-grade 保留同一主评分，补充句点、数值敏感性和跨塔关联。原始推理见各批次 `out.jsonl`，题面、长度、设备映射和首位抽核见 `summary.json`。OS03-replay 执行[单测及重放](../../tests/test_semantictransfer.py)，复算并逐字节比对 [306 行作答](answers.csv)、[459 行变化](moves.csv)、[66 行联合](joint.csv)、[60 行区域](region.csv)、[52 行关联](association.csv)，均通过。发布副本按 OS03-grade 的 `artifacts.json` 核 SHA-256。
