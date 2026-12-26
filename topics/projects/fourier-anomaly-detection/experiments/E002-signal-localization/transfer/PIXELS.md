# E002 跨产品整类像素 AP

2026-12-26 · [迁移协议](DESIGN.md) · [评分实现](pixels.py) · [合成测试](tests/test_pixels.py)

## 输入和职责

质量包的 [RGB 进程](worker.py) 负责逐图核验压缩文件、原尺寸 RGB 与本档有效 RGB 的散列。仅在该包完成封存后，独立像素进程调用 `transfer.pixels.score(directory, scratch)`。该函数使用 [sealed_predictions](../signalops/pixels.py) 校验请求摘要、封存文件和逐行身份、有效图及成功状态。按 [cohort](cohort.py) 的 `meta/cohort.json` 核对私有名册和匿名帧清单的 SHA-256，再比对请求中的原文件、带尺寸的 RGB、有效图散列和每图几何。评分进程不再读取原始 RGB。

首张查询图确定库与产品。请求中每个匿名标识须唯一，校准与查询的并集必须恰好是整类名册。校准只能来自该类训练正常组，查询只能来自该类测试组。检查组隔离、每图角色及 A0/A1/A2 对应 A、B 对应 B、C 对应 C。掩码按工业数据根目录的相对路径读取，核对原文件 SHA-256、原图大小、方向和像素数。按 PNG 单通道非零值取前景，调色板按原索引。微小图满足前景非空且面积严格小于 0.25%。校准图不占用热图文件空间，不进入 AP 或同图排序。

## 变尺寸、排序与回执

每个方法的 `scratch/<method>.f32` 按查询顺序连续存放单通道 FP32。源偏移按有效宽乘高递增，目标偏移按原宽乘高递增，均按像素计。请求外接尺寸只供调度。逐图检查字节数、`map_sha256`、非负有限值。调用 [to_native](../signalops/windows.py) 将每张图回映到整类原分辨率缓冲区的对应段。累计像素必须小于 2³¹，位置索引升为 int64。

微小图沿用 [同图排名](../redistribution/PIXEL.md) 与 [原实现](../redistribution/pixel.py) 的八连通域编号、同图全部背景和同分分摊。各域并集逐像素核对 AP 前景。对每种方法先在原分辨率段上调用 `_rank`，然后把整类 FP32 位模式左移一位，统一正负零并在低位加入前景标签。只调用一次 [gpu_ap](../signalops/windows.py)，以整类排序和相同分数组计算 AP，FP64 归约。下一方法覆盖同一缓冲区。

- `ranking.jsonl` 按请求方法、查询顺序写每张微小图的 `uid`、`method` 和 `regions`。后者为 `_rank` 原返回列表，下标加一为域号。类内无微小图时文件为空，仍计算全类 AP。
- `pixel.json` 最后写入，含 RGB 封条散列 `seal`、各法 `ap`、总原图像素 `pixels`、总前景像素 `positive`、查询数 `n`、排名文件散列 `ranking`、微小图数 `tiny`、微小域数 `regions`、GPU 分配峰值字节 `peak` 和服务时间 `time`。计数均不乘方法数。`gt` 为查询顺序逐条拼接 UTF-8 编码的 `uid/mask_sha/pixels\n` 后的 SHA-256，无掩码时第二项为 `None`。服务时间不进入算子延迟。

## 核验边界

本文件记录锁前 CPU 合成核验（local-measurement）。在 E002 目录以 gpu39 既有 Python 环境、E001 代码路径、临时环境变量和空 GPU 可见列表执行以下测试。测试自行创建临时合成名册、PNG 和封存记录，未使用真实数据或运行目录。

```bash
export E002_RUN=/tmp/e002-transfer-pixels-synthetic-unset
export E001_RUN="$E002_RUN" E002_BASE="$E002_RUN" E002_PREV="$E002_RUN"
export PYTHONPATH="$(cd ../E001-resolution-sensitivity && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
~/vtc-envs/fad-e002-gpu39/bin/python -B -m pytest -q -p no:cacheprovider transfer/tests/test_pixels.py -x
```

19 项通过。首次全同分 AP 的测试使用浮点全等，合成真值逐项求和产生末位舍入，改用绝对容差 10⁻¹⁵ 后复测。测试覆盖混合尺寸、非零调色板索引、空掩码、跨图同分、缺失或重复身份、阶段和角色错配、文件篡改、负值和非有限值、无微小域类别。测试以整数倍重复采样和按唯一分数求精度的 CPU 参照替换两个 CUDA 接口。生产函数仅走 GPU，实际回映、GPU 排序、峰值与真实整类运行在此阶段均为 unverified。
