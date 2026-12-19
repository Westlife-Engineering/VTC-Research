# 冻结项与本轮实际设置

左边是计划里不能改的项，右边是这一轮实际用的值和它在哪里被核对过。核对的结果在 [../runs/checks.csv](../runs/checks.csv)，运行时的完整配置在 [native_run.json](native_run.json)。

## 模型与运行环境

| 项 | 本轮实际 | 核对方式 |
|---|---|---|
| 模型 | Qwen2.5-VL-7B-Instruct，修订 `cc594898137f460bfe9f0759e9844b3ce807cfb5`。本地目录 `~/vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct`，离线加载，没有下载任何东西 | 目录里 15 个文件的大小和 sha256 与 E003 封存的 `assets.lock.json` 一致 |
| 精度与注意力 | BF16；语言模型 `Qwen2_5_VLSdpaAttention`，视觉塔 `Qwen2_5_VLVisionSdpaAttention`；TF32 关闭 | 每个 worker 加载模型后的断言 |
| 视觉塔的注意力调用 | 库自带的调用，未改动。它传的是三维张量加布尔掩码，实际走逐元素的数学内核 | 每条逐图记录的 `vision_call` 都是 `library-sdpa-math` |
| 加载代码 | S2Prune 的 `s2prune/qwen.py`。仓库 `yuanyuanjia71-spec/S2Prune`，提交 `de3e6d497bc03e286c29fd79a3e443d76864a140`，外加 E003 封存的补丁 | `s2prune/` 下 6 个文件的 sha256 与锁一致 |
| 环境 | `~/vtc-envs/block-local-official/s2prune/bin/python`：Python 3.10.18、Torch 2.4.1+cu121、Transformers 4.49.0、NumPy 1.24.4。选格内核用 g++ 9.4.0 编译 | 收尾时读取 |
| 显存分配 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 每个 worker 记录的后端信息 |
| 硬件 | gpu41，8 × RTX 3090 24 GiB，一卡一个进程，不与别人的进程同卡 | [../runs/gpu_windows.csv](../runs/gpu_windows.csv) |

## 数据与划分

| 项 | 本轮实际 | 核对方式 |
|---|---|---|
| 清单 | `VisA.json`、`MVTec.json`，从 E006 运行目录复制进本轮的运行目录 | sha256 与 E003 的 `assets.lock.json` 一致：VisA `c72db38084ed…`，MVTec AD `1605f0855db7…`。见 `native_run.json` 的 `manifests` |
| 图像角色 | E005 的划分：正常库每产品至多 32 张纯正常的 dev 图，按加盐哈希的秩选取，MVTec AD 的 toothbrush 只有 12 张；其余为校准和测试 | `e007.data.partition`，与 E005 的 `protocol.partition` 在同一份清单上结果相同 |
| 范围 | VisA 12 个产品：正常库 384 张，校准 6,932 张，测试 2,162 张，其中微小缺陷 722、正常 962、其余异常 478。MVTec AD 15 类：正常库 460 张，校准 2,908 张，测试 1,725 张，其中微小缺陷 123、正常 467、其余异常 1,135 | 与 E006 的 672² 归档逐图对齐，图 ID 和顺序完全一致 |
| 原图 | `~/VTC-Research-routing/.tmp/ivr/industrial/` 下，只读 | 每张图使用前核对文件字节的 sha256、解码后的尺寸、像素的 sha256 |
| KSDD2 | 不跑 | — |

## 读出与判分

| 项 | 本轮实际 |
|---|---|
| 提示 | `Does this image show a defective product or surface? Answer yes or no only.`，与 E006 相同 |
| 语言回答 | 所选视觉行保留原图里的 M-RoPE 位置，完整预填一遍，取第一答案位 FP32 log_softmax 下 Yes 与 No 的对数概率之差。每图每个配置回答一次 |
| 阈值 | 每个产品、每个配置，取该产品正常校准分的第 ⌈0.95n⌉ 小值，严格大于才报警。阈值只来自校准图，见 `../results/thresholds.csv` |
| 指标 | 检出和误报按图合计。AUROC 与 AP 在产品内计算后对产品等权平均。AUROC、AP 的实现与 scikit-learn 的定义一致 |
| 微小缺陷 | 掩码占原图不足 0.25%，与 672² 下是同一批图 |
| 区间 | E006 的配对重抽程序 `stats_bootstrap6.py`，原样加载：产品内按标签分层整组重抽，校准组另抽并重定阈值，2,000 次，seed 42，同一组重抽用于两种分辨率和所有配置 |

## 这一轮自己的代码

决定显卡结果的 10 个文件（`common.py`、`data.py`、`features.py`、`bank.py`、`select.py`、`signals.py`、`vision.py`、`score.py`、`worker.py`、`kernel.cpp`）的 sha256 记在 `native_run.json` 的 `code` 里。正式运行期间只改过一次 `worker.py`（一处导入写错），在第一个结果分片完成之前；每个 worker 退出记录里的代码哈希都与最终的相同。这些文件在运行结束后没有再改动。
