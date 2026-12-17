# E006 外部检测器与热图选点

2026-12-17 · Tier 3 · gpu41 四线程 CPU KSDD2 小试通过。正式开发、逐产品校准、三库测试和 CUDA 路径由本轮运行台账分别记录。

## 冻结资产与方法

| 路径 | 固定实现与预训练权重 |
|---|---|
| PatchCore224、PC_MAP_1、PC_MAP_5 | PatchCore `fcaa92f124fb1ad74a7acf56726decd4b27cbcad` 的 `PatchCore._embed`、`ApproximateGreedyCoresetSampler`、`FaissNN` 和 `PatchMaker.score`。骨干为 TorchVision 0.19.1 `Wide_ResNet50_2_Weights.IMAGENET1K_V1`。权重 SHA-256 为 `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8`。PatchCore 源码为 Apache-2.0。[TorchVision V1 权重](https://pytorch.org/vision/0.19/models/generated/torchvision.models.wide_resnet50_2.html#torchvision.models.Wide_ResNet50_2_Weights) · [上游推理](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/patchcore.py#L203) |
| AnomalyDINO672、DINO192 | AnomalyDINO `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0` 的 `DINOv2Wrapper`、`run_anomaly_detection` 和 `mean_top1p`。DINOv2 ViT-S/14 无 register，代码 `7764ea0f912e53c92e82eb78a2a1631e92725fc8`，官方 LVD-142M 权重 SHA-256 为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。AnomalyDINO 与 DINOv2 源码及 DINOv2 权重为 Apache-2.0。[特征提取](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/backbones.py#L86) · [检测代码](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/detection.py#L144) · [DINOv2 入口](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py#L83) |

2026-12-17 用 GitHub 提交记录、Git tree 和 codeload 归档核对源码。运行时重建 Git tree，校验入口包每个 Python 文件的 blob 和两份权重全文哈希。URL、tree 和字节数见[资产锁](experts/assets.json)。TorchVision V1 对应原仓库 WR50 的 `pretrained=True` 入口。DINOv2 用固定快照的 PyTorch SDPA 路径及本地权重。[WR50 源码](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/backbones.py) · [DINOv2 attention](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/layers/attention.py)

- **共同图像。** 校验原文件和解码后 RGB 的 SHA-256，保留存放方向和完整边界。模型以 B1、FP32 运行，关闭 TF32 与 xFormers。使用 ImageNet 均值和标准差。同行 Qwen 数据路径也以此 RGB 口径锁定原图。[工业输入清单](../E003-industrial-quality/defects.py#L155) · [Qwen 原图路径](../../shared/engine.py#L50)
- **PatchCore224。** 整图双线性缩到 224²。原仓库的 MVTec 示例将短边缩到 256 再中心裁到 224²。取 layer2、layer3、3×3 patch、stride 1、1024→1024 嵌入，得到 28×28 格。按产品从同一有序正常图清单建库，seed 42、128 维投影、10 个起点、10% 近似贪心 coreset。CPU FAISS `IndexFlatL2` 一次查前五邻。连续图分取首邻平方 L2 的图内最大值。仓库与论文的邻域重加权读出有差异。[上游预处理](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/datasets/mvtec.py#L60) · [coreset](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/sampler.py#L141)
- **AnomalyDINO672。** 整图双三次缩到 672²，再走作者的最后块 patch 路径。原包装器按短边缩放后裁至 patch size 的倍数。本轮保留全部 48×48 格，关闭前景过滤和旋转增强，复用同一正常图清单。CPU FAISS 对 L2 单位特征作精确单近邻，平方 L2 除以 2。连续图分取最大的 23 个距离均值。[上游特征规则](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/backbones.py#L96) · [上游聚合](https://github.com/dammsi/AnomalyDINO/blob/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0/src/post_eval.py#L306)
- **三套选点。** DINO192 沿行列对 48² 原始距离图作 2×2 最大池化。PC_MAP_1 和 PC_MAP_5 分别用首邻与五邻均值的 28² 原始平方距离，按单元覆盖面积映射到 24²。三者均按格分降序、格号升序截前 192。Qwen runner 按同一图像指纹取回原行和 M-RoPE 位置，送入前按原格号升序排列。三项沿用同一 Qwen 提示与单次 Yes/No 判分，两个直接检测器各自校准连续图分。[实现设计 §4–5](IMPLEMENTATION.md) · [热图代码](expert_maps.py)

## 环境、正常库与调用

使用 gpu41 的 `~/vtc-envs/block-local-official/s2prune/bin/python`，Python 3.10.18、Torch 2.4.1+cu121、TorchVision 0.19.1+cu121、NumPy 1.24.4、Pillow 10.4.0。额外包安装在新树的 `.tmp/e006/expert/isolated`，其中 FAISS CPU 1.8.0.post1、SciPy 1.11.4、scikit-learn 1.5.2、OpenCV 4.11.0.86。PyPI wheel 元数据子请求超时后，改用官方 release JSON 选择 wheel，按条目 SHA-256 核对后离线安装。[额外依赖](experts/requirements.txt) · [wheel 核验](experts/download_wheels.py)

~~~bash
cd /home/zengzx/VTC-Research-routing-E006
E6="$PWD/topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression"
A="$PWD/.tmp/e006/expert"
P="$HOME/vtc-envs/block-local-official/s2prune/bin/python"
mkdir -p "$A/tmp" "$A/mpl"
export TMPDIR="$A/tmp" MPLCONFIGDIR="$A/mpl"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"$P" -B "$E6/experts/download_assets.py" "$A"
"$P" -B "$E6/experts/download_wheels.py" "$A/wheels"
"$P" -m pip --disable-pip-version-check install --no-cache-dir --no-deps --no-index \
  --target "$A/isolated" "$A"/wheels/*.whl
~~~

资产下载器可用于重建，初次下载的实跑脚本在 `.tmp/e006/expert/acquire.sh`。已有源码、依赖和权重可以复用，运行器会重校验。运行分片用小试源快照，独立记录命令、Python 环境、入口指纹及起止时间。

~~~bash
export PYTHONPATH="$A/isolated" CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 MPLBACKEND=Agg
"$P" -B "$SNAPSHOT/expert.py" --assets "$A" --dataset KSDD2 --phase smoke \
  --device cpu --threads 4 --manifest "$INPUT_JSON" --output-dir "$ATTEMPT/out" \
  --run-id "$RUN_ID"
~~~

- 输入一个产品的 JSON 对象，含 `product`、有序 `references` 和有序 `queries`。每条含 `id`、`path`、文件 `sha256` 和 RGB `pixel_sha`，可带 `size`。相对图路径以输入 JSON 所在目录为基准。执行端按 E005 分组和 E006 角色生成清单，expert runner 核验跨角色 ID、文件和像素重叠。
- 首批分片原子冻结正常库至 `$A/banks/formal/<dataset>/<product>/`。dev、cal、test 复用该产品的参考顺序、软件协议和内容哈希。参考变化、同产品协议变化或缓存字节变化会停止分片。smoke 使用 `$A/banks/smoke/`，并在独立进程重建上游正常库作小批对照。
- 每次 attempt 使用一个空输出目录。验收入口是最终的 `manifest.json`，包含 `dataset`、`phase`、`product`、`protocol_sha256`、`references`、`bank`、`queries`。消费端按原图 ID、文件及像素指纹连接。读取相对于输出目录的 `npz.path` 并验证 `npz.sha256`。

KSDD2 小试首条输出节选。

~~~json
{
  "id": "KSDD2/train/11510.png",
  "scores": {
    "AnomalyDINO672": 0.10878788129143092,
    "PatchCore224": 1.6118907928466797
  },
  "npz": {
    "path": "queries/000000.npz",
    "sha256": "c1445650273973cdd8eb44d9590c4bc9432c23c38b67a05eee6766f0c0f822eb"
  }
}
~~~

| NPZ 键 | 形状与含义 |
|---|---|
| `dino_raw` | 48×48、平滑和上采样前的原始距离 |
| `pc_neighbors` | 28×28×5、平方 L2 升序的 FAISS 距离 |
| `dino_neighbor_ids`、`pc_neighbor_ids` | 与距离同格对齐的 FAISS 行号。DINO 按正常图和图内格顺序寻址，PatchCore 经 `patchcore_coreset_rows.npy` 回查原库图与格 |
| `dino192_heatmap`、`pc_map_1_heatmap`、`pc_map_5_heatmap` | 24×24 行主序选择分 |
| `dino192_order`、`pc_map_1_order`、`pc_map_5_order` | 192 个唯一零基格号，按选择顺序保存 |

## KSDD2 小试证据

gpu41 私有根内逻辑 Run `20261216T204514Z-gpu41-686fe8ef3ee442d5803206283530dfb4`，`attempt-001` 的 `rc=0`。根为 `.tmp/e006/runs/<Run ID>/attempt-001/`。软件协议 SHA-256 为 `853bee7d4fb2e22b546519180c51dedf8368e0bd091b003e5f0e63a04920e4a9`。

| 本地证据 | SHA-256 |
|---|---|
| `out/manifest.json` | `74b21fb6072f8d99e3746038e35f272c3080bbec91e893acccd9d28d41c3a6e3` |
| `out/upstream-regression/verification.json` | `d2d1bd77ab935d95abc73c2ba1cc70d9624007ae98fa9d038837e21f4b5636cc` |
| `.tmp/e006/expert/banks/smoke/KSDD2/surface/bank.json` | `ecf95907223361bdfa4af9dff5ba9fef06036d5891d5006313f52223a068855e` |
| `wheel-lock.json` | `d12b4db5d1def7b7138970376fe0cfe251e8de23763766f569750592bcd0cd49` |
| `pip-freeze.txt` | `30476ef476f545c74f265db4853c8f31e03e6944e5be9fffd58bd4f2fd854df0` |

- **上游回归，local-measurement。** 同一 32 张有序正常图分别重建上游与适配器索引。独立进程对 `KSDD2/train/11510.png` 和 `KSDD2/train/10244.png` 调用 PatchCore 官方 `fit`、`_predict`、FAISS 查询，以及 AnomalyDINO 官方 `run_anomaly_detection`。用无损 672² PNG 保留本轮全图缩放和原像素方向。上游 AnomalyDINO 函数在 CPU 模式仍请求 CUDA 同步，小试仅在该进程的 `src.detection.torch` 命名空间将 CPU 计时同步设为空操作。两个图级分数、DINO 距离和 PatchCore 五邻距离均逐项相同，三套选序及 PatchCore coreset 行号也相同。上游单近邻与一次五邻查询首邻的逐格最大差为 `9.5367431640625e-7`。
- **输出与几何，local-measurement。** 16 张图完整输出。7 项[几何测试](test_expert_maps.py)验证常数图、面积守恒、四角与内区脉冲、横纵方向、2×2 最大池化、同分顺序、近邻数和 DINO 读出。跨分支连接以原文件、RGB 指纹和 24² 行主序为准。
- **运行耗时，local-measurement。** 四线程单进程，32 张库图建库及检查 44.9 s。16 张图逐图均值 2.937 s，DINO 编码 1.060 s、精确检索 1.685 s，PatchCore 编码 0.134 s、精确检索 0.051 s。共用的视觉前向与检索只计一次。包含独立上游回归的整轮墙钟为 162.1 s。这组数据用于估计排程。正式延迟以独占硬件、预热与配对条件下的测量为准。[资源计量规范](../../../../../protocols/latency-measurement.md)
