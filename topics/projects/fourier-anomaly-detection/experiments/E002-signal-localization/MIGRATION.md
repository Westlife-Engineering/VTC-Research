# E002 的 RTX 2080 Ti 迁移评估

2026-12-26 · [下一步交接](HANDOFF.md) · [本机环境](RUNBOOK.md) · [测量表](results/migration/memory.csv) · [证据及编译摘要](results/migration/evidence.json)

**建议把后续 RGB 算子研究放在 gpu39，沿用 FP32，先把查询和整类像素评分分开。** gpu41 已完成显存审计和目标架构的离线编译。gpu39 的只读 SSH 检查未取得机器回显，未在该机安装、编译或开跑。目标机资源状态为 `unchecked`，执行为 `not-run`。结论限于 E002 的信号算子，不包含 E001 视觉模型推理或训练。

## 兼容性依据

- [NVIDIA CUDA 架构表](https://developer.nvidia.com/cuda/gpus)列出 2080 Ti 为 7.5、3090 为 8.6。[RTX 20 系列规格](https://www.nvidia.com/en-gb/geforce/graphics-cards/compare/?section=compare-20)列 2080 Ti 为 11 GB。[cuFFT 12.1 第 1 节](https://docs.nvidia.com/cuda/archive/12.1.0/cufft/index.html)支持单精度变换。[NVCC 12.1 的 GPU 架构选项](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-compiler-driver-nvcc/index.html)支持 Turing 目标。以上及下文在线文档查阅于 2026-12-26。
- [gpu39 既往设备实测](../../../fourier-backbone-landscape/experiments/E008-qwen25vl-3b-fourier-finetune/FEASIBILITY-SMOKE.md#设备输入与计时边界)于 2026-12-11 记录 10 张 11,264 MiB 卡、驱动 525.105.17、工具包 11.8。当次驱动高于 [CUDA 12.1.1 发布说明表 2](https://docs.nvidia.com/cuda/archive/12.1.1/cuda-toolkit-release-notes/index.html)的 Linux 12.1.x 小版本兼容下限 525.60.13。该条件不能替代目标机的动态链接和算子测试。还需复查磁盘和本地数据。当时 `/home` 仅剩约 44 GiB，单个全开发 Run 的解码缓存已约 11 GB，另有数据源和逐包临时响应。
- gpu41 本地验证（local-measurement）使用 PyTorch 2.4.1+cu121，编译架构包含 `sm_75`。原有两份辅助库为 `sm_86`。在 GPU 不可见的进程中用本机 nvcc 11.1.74 对 [积分窗、投影与 AP](signalops/integrals.cu)和[最近块](expansion/nearest.cu)执行 `-std=c++14 -O3 --shared -Xcompiler=-fPIC -arch=sm_75`，`cuobjdump --list-elf` 均读到目标 cubin。原文件未改，未加载执行新库。命令和输出见 [X](ADDITIONAL-RUNS.md) 的 `logs/target-check-20261226T042828Z.{command,log,exit}`。

## 哪些步骤可能超显存

[审计程序](additional/capacity.py)只读已验收的开发任务，按包复核预测和 AP 回执，按会话、卡 UUID 和真实 PID 汇总监控。下面为 gpu41 测量。前两列是单进程的 PyTorch 已分配峰值，可能发生在不同包。第三列为同项工作的查询与评分进程共同出现时，设备采样的最大合计，包括并发与缓存，不含占位等其他进程。各列不能相加，采样也可能漏掉峰值。

| 开发记录 | 查询 GiB | 像素 AP GiB | 同卡采样 MiB |
|---|---:|---:|---:|
| P2b | 2.40 | 8.86 | 10,046 |
| X 多种分解及正常参考子集 | 8.30 | 5.45 | 10,604 |
| Y 多位置频谱 | 3.80 | 8.86 | 9,976 |
| U 方向与相关 | 3.82 | 8.86 | 9,946 |
| V 重复筛分 | 1.21 | 8.86 | 9,918 |
| J 全图分散度 | 0.33 | 8.86 | 9,770 |
| H 外圈匹配与相位 | 3.80 | 8.86 | **12,096** |

- 查询最大值出现在 Fabric 原尺寸 `K16Dir`。已分配 8.30 GiB，X 查询最大保留池约 9.60 GiB。新设计的 16 张正常谱缓存还没有实测峰值。
- 全开发集 Fabric 共 156 张 2448×2048 图，即 782,106,624 个原坐标评分。单份 32 位键就占 2.91 GiB，排序还需输出和工作区。H 的 `--parallel 3` 质量会话中，有一次四进程合计达 12,096 MiB，超过目标卡 832 MiB。相同调度有超显存风险。不要根据平均利用率推断峰值。
- 工程建议（workspace-inference）为先按物理卡串行，每包先封存 FP32 响应，退出查询进程或将评分迁至独立卡。必要时缩小工作分块，保持窗口、边界、参考数与归约定义。如果整类排序仍不合适，按原始 FP32 键做精确分块排序和全局归并，合并跨块同分组，统一正负零，保留 FP64 的 AP 贡献及累加。分块 AP 取均值、量化分箱、下采样都会改变评估。

## 目标机放行检查

1. 在独立 Run 重建两份辅助库。除 [run.sh](run.sh) 外，[输入准备](explore/prepare.py)、[调度](expansion/runner.py)、[验收](expansion/verify.py)和[卡释放](additional/released.py)均绑定过 gpu41 的路径、主机、设备或摘要。保留历史锁，按目标机重建依赖与新锁。还要更新[评分元数据](signalops/score.py)和[归档](signalops/closeout.py)的硬件标识。禁用 TF32、自动混精和快速数学，保留 FP32/complex64 及原本更高精度的操作，batch 1。
2. 比对[开发输入指纹](results/migration/dev-inputs.csv)与[实际尺寸](results/geometry.csv)，先做 CPU 合成对照、同分及边界检查。在有执行授权的目标机上，优先覆盖 N 档 Fabric 最重查询、全类 AP 和长宽比极端的 Sheet Metal，再验四档几何、参考顺序、同一输入的阈值、图分、两窗、进退和 AP。
3. [PyTorch 数值准确性说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)明确跨平台浮点结果可能有差异。固定精度不能承诺跨架构逐位相同。沿用[独立 CPU 核查](signalops/verify_rgb.py)，[gpu41 参照](results/backend-check.csv)中开发 M 档 Q01、Q11 各 926 张的有序两窗在同一匿名键下均一致。将算法误差、同分键变化与后端误差分开查。有未解释的决策或指标偏移时暂停扩展，保留失败记录。耗时在同一台目标机上重新配对。
