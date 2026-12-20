# E001 Real-IAD 正常库

2026-12-20 · gpu41 · [E001 计划](PLAN.md) · [Real-IAD 数据锁](../E003-real-iad-scorer/DATA.md) · [共用评测](../MLLM-EVALUATION.md)

## 来源与图序

读取 E003 冻结的 Real-IAD 1024 发布修订 `6713deac4c5fb286c2139b2d674258a25af5ddde`。正常库从 `role=bank` 取 24 类，每类 32 件、每件恰取一个相机视角。按 E003 的 SHA-256 `42/bank/<group_id>` 排实物，再轮流赋予 C1–C5。各类得到 7/7/6/6/6 图，库内先排相机、相机内保留实物哈希序。AP192 每相机的首张图固定为模板。全部库的视角、顺序及对应 JPEG 的压缩字节和 decoded RGB 都绑定到数据锁。建库从 ZIP 原位读取并逐图校验。

仅 merger 的风险标定从冻结 `role=calibration` 中取正常实物，先排除 E002 二元校准的全部 240 个实物组，再按 `42/E001-realbank-merger-calibration/<group_id>` 排序并以同样相机轮转取最多 32 件。清单核对得到 switch 24 件、wooden_beads 30 件、其余各 32 件。训练池、开发设计、封存复核、整类留出及历史评测库没有图像进入拟合。E003 S0 的训练特征仍仅为最终 merger，E001 的历史层特征放在独立的 E001 运行目录。

| 冻结标识 | SHA-256 |
|---|---|
| E003 `data/lock.json` | `3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf` |
| E003 `data/catalog.jsonl` | `f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da` |
| E002 `real-design/calibration_images.jsonl` | `6582ef399e7b40dec0ea4b756fcc5e7cb0fcf16af51e4540fd6bce1e7dd04029` |
| 全部 24 类有序建库源与标定源，文件还未解码 | `767cd937eb42d5c625c6260a830251dcaab7282bab8a7323ee6a051ce08df443` |

## 方法与比较边界

完整 Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5` 视觉塔，Torch 2.4.1+cu121，Transformers 4.49.0，BF16 SDPA，FP32 检索关闭 TF32。采用 E001 的单图 RGB 双三次缩放 672² 和原处理器，核对视觉塔恢复的 24×24 栅格。两档都选原 merger 行，固定 192/576 与 72/576，按原索引升序交回 E001。[宿主与处理](ivt/model.py) · [选格规则](bank/router.py)

| 方法 | 参考范围 | 用于当前请求的信息 |
|---|---|---|
| AP192 | 查询对应相机 6–7 张，模板为该相机首图 | block 16 的近邻异常分与首图相似度，按已有公式稳定取前 K |
| P61-160510 | 同类 32 张五相机混合正常图 | merger 与 block 8/16/24 的异常图。用整张参考图留一构建四层正常图及统计量，固定 E006 门限与五动作；低集中分支用整图留一 merger 生成的 `window3` |
| merger-only | 与 P61 同一 32 图库 | 风险与集中度仅用 merger，参考近邻与 `window3` 沿用同一库。风险标定使用独立正常图经过全库检索得到的异常图，并保留 E006 的数值门限 |

E006 的在线 P61 每产品要求 12–32 张正常标定图，单相机 6–7 张无法满足该下限。P61 的五动作不含 AP192，P61 与独立 AP192 的系统比较同时改变视角范围、库大小与选择规则。P61 与 merger-only 保持同一库与动作池，风险标定采用上述各自锁定的来源。P61 的 GPU LOO 用 E007 同样的余弦、分块和整图排除定义，旧 E006 辅助层统计由 CPU GEMM 计算。新库保留原定义及门限，数值属于新图像和新运行，不能用于旧来源的逐位对照。[E006 标准化与门限](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/efficiency/signals.py) · [E006 整图留一](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension/adaptive/normal_support.py) · [E007 库检索](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py)

库范围只由冻结类别和相机元数据决定。只有有库臂接收这些字段。查询图全量视觉塔之后才读库，语言端只收原查询图被保留的行。汇总附上查询相机、该臂实际参考数及模板 ID。另用同图同档全量和无库路径配对。不同臂的风险标定统计不替代统一的 Full 二元报警阈值。

## 执行与接口

GPU 建库命令尚未实跑。先验证 E001 的宿主资产回执 `$IVT_RUNS/provenance/assets.json`，使用获批 GPU 和 CPU 亲和性。可重复 `--category` 只建评测共同子集覆盖的类别，可重复 `--method` 限定臂。省略两标志则依次建 24 类三臂。运行日志写入 E001 独立运行目录。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES="$gpu" taskset -c "$cores" "$PY" -B -u -m realbank.build \
  --output "$IVT_RUNS/E001/realbank/$build_id" \
  --category "$category"
```

单产品目录完成后原子发布，重跑复核已有文件摘要及源图序。每类三臂共享同一组 BF16 张量文件，预计约 666 MiB 或全量约 15.61 GiB，另有少量 JSON 与正常图阵列。AP192-only 约 180 MiB/类。每类 `bank.json` 记录图序、模型与数据锁、逐图特征、张量与资产摘要、标准化位置/尺度和正常图阵列。加载只取所选臂字段，AP192 只读所选相机的切片。若同一进程需要在线比较所有臂，预载仅评测所需类别。已有历史 bank 和 S0 缓存独立。

```python
from ivt.route import Arm, Selector
from realbank import RealBankSelector

free = Selector({"uniform", "norm"}, host.device)
selector = RealBankSelector(
    bank_root, {"AP192", "P61-160510", "merger-only"},
    [("Real-IAD", category)], delegate=free,
)
arm = Arm("AP192", 3)
prepared = host.prepare(image, prompt, arm, edge=672, check=True)
indices, detail = selector.pick(
    arm, prepared, ("Real-IAD", category), camera=camera, trace=True,
)
```

源码依据当前工作树基线 `2151f9edf2c0033143d152fbfdaee1a89d00d90c` 中的 E001、E006、E007 文件与新增 [realbank](realbank/) 代码。已读并核对实际 (672, 576, K=192/72) 路径、来源角色和相机顺序。

## 2026-12-21 建库核验

`local-measurement` · gpu41 RTX 3090 物理卡 1。用同一台冻结宿主一次构建全部 24 个产品库，launcher 用时 539.15 秒，逐秒 NVML 显存使用峰值 18,846,253,056 字节。768 张参照图，每类 32 张。独立标准化用 758 张正常图，switch 24 张、wooden_beads 30 张，其余 22 类各 32 张。逐类复读 `read_bank_manifest`，按归档实际长度与 SHA-256 核验全部 `bank.safetensors`，共 16,760,561,856 字节。对品类名到 `bank.json` SHA-256 的字典计算 `ivt.spec.digest`，结果为 `88251e52e2e28240ba4c6dc11f75cf4e80eed6658ab8bee084796bb88cca5007`。这一阶段只验建库与来源，检索的在线代价由[独立计时](REALTIME.md)给出。

源码基线 `d02405b2b543db80eba2264bbd0086e3b7d631bb`，完整快照与作业记录在 `$IVT_RUNS/E001/real-jobs/20261220T162720Z-gpu41-4df90efba8f84eef9b12132af3160aaa/`。其中 `request.json`、`exit.json` 的 SHA-256 分别为 `858b56783981f7272f38eeb01b151e32ee4854c0cf0eb717b665631f3ca6807f`、`e2c459ccef57c17a5cf4aa90ea34073a1cd666900db76f611993e85ef5f76855`。原命令在 E001 目录加载环境后运行。

```bash
"$PY" -B -u -m real_eval.job 1 E001 bank realbank.build --output "$IVT_RUNS/E001/realbank/v1"
```
