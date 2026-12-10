# gpu41 单卡 RTX 3090 延迟重测计划（覆写 E002 & E003）

**已验收并归档 · 2026-12-09。** E002、E003 共 66 个测速组合通过验收。[结果解读](../../reports/gpu41-single-gpu-latency.md)

**原计划（2026-12-08，Tier 2）。** 不新开 `E006`；验收后直接用单卡 RTX 3090 数据覆盖 `E002`、`E003` 报告的效率主表（旧 `legacy-gpu39-*` 原始 Run JSON 保留并标为 `superseded`）。本轮不含 `Bifocal-128`。

## 1. 并行卡分配与实验范围

两组实验各独占 **1 张完全无外来进程的 RTX 3090（24 GiB）**，可**跨 NUMA 并行**（空 2 卡时并跑，预计 **25–35 分钟**收工；若先空 1 卡则先起一组，空出第 2 卡立即并发）：

| 组别 | 独占硬件与绑核 | 测速臂（各自含锚点，同卡内算加速比） | 备注 |
| --- | --- | --- | --- |
| **E002（5 臂）** | 1×RTX 3090（优先 NUMA 0，GPU 0–3） | Vanilla (576)、F256、F144、F64、F36 | 同卡出 5 臂预算曲线 |
| **E003（6 臂）** | 1×RTX 3090（优先 NUMA 1，GPU 4–7） | Vanilla (576)、F144、MQT-144、TokenPacker-144、VisionZip-144、CDPruner-144 | 同卡出 144-tok 横向对比；两卡的 Vanilla/F144 另作卡间一致性复核 |

## 2. 测速口径与防错底线

- **固定输入**：`DocVQA val` 问题 ID `56438`（1531×1468，336×336 `pad`，`vicuna_v1`），FP16，LLM `sdpa`，`batch=1`，贪心解码，禁用 EOS 固定生成 `1 / 16 / 64` token。每臂独立进程，杜绝 monkey patch 泄漏。
- **四档测量**：
  1. `probe`（不计速）：核对视觉塔、各臂附加模块、32 层 LLM 与 KV cache 均在同一张卡，检查实际视觉 token 数、有限 logits、FP16 KV 字节数，用 `torch.profiler` 记录 SDPA 实际内核。
  2. `continuous`（20 预热 + 100 正式）：用两个 CUDA event 测视觉塔入口至首 logits 的经过时间，期间可能包含 GPU 等待。
  3. `clean`（`1 / 16 / 64` token，20+100）：从内存 RGB 图和问题计至生成返回并同步，关闭计时钩子；1 token 端到端延迟作为 TTFT 近似，同时记录 16/64-token 端到端延迟、显存基线与峰值，核对同臂贪心前缀。
  4. `segments`（`16 / 64` token，20+100）：拆解 `preprocess / vit / compressor / projector / prefill / decode (TPOT)`。边界防重计/漏计：
     - `VisionZip`：`vit` 仅计内层 `tower.vision_tower`，选点合并差值记入 `compressor`；
     - `MQT` / `TokenPacker`：压缩与投影一体，仅记 `compressor`（`projector=0`）；
     - `CDPruner`：CLIP 文本塔 + `visual_projection` + DPP + gather 记 `compressor`，全 576 投影记 `projector`。
- **硬验收门槛**：核算插桩残差（`|segments_sum - instrumented_wall|` 与 `|instrumented_wall - clean|`）；每秒守卫卡上进程、频率、功耗、温度与降频位，遇外来进程立即作废重测该臂；100 次按每 25 次查四段中位数，确认无双态跳变。

## 3. `gpu41` 资产缺口与代码改动（2026-12-08 只读实查）

- **已就绪（0 下载）**：`/home` 剩余 **1.3 TB**（`/` 与 `/tmp` 仅 5.3 GiB，临时目录强制放 `/home`）；`~/vtc-envs/fourier-llava/env`（`torch 2.5.1+cu124`、`transformers 4.40.2`、`lmms_eval@9a895c44`）；Vanilla、CLIP 权重、Fourier 全部 4 档权重（256/144/64/36）及 `DocVQA` 缓存均在机上。
- **已知缺项（共 ~26.4 GiB）**：
  1. 权重 2 份：`gordonhu/MQT-LLaVA-7b@089bfb3094e9`（13.13 GiB）、`sunshine-lwt/TokenPacker-7b-144token@204173b35d1a`（13.19 GiB）；
  2. 小文件（< 5 MiB）：CDPruner 用 CLIP 5 个 tokenizer 文件（3.45 MiB）+ MQT/TokenPacker/VisionZip 精简源码（复用 `E003/assets.py` 拉齐校验）；

**代码落位与执行 agent 自主边界**。不新建平行实验目录：单卡兼容、缓存路径与分段计时逻辑**直接原位修改 `E002` 与 `E003` 现有代码**（保留 `turing-pair` 分支兼容旧单测）；纯现场调度、跨 NUMA 启动与遥测守卫脚本可按需放仓外 run 目录 `launch/`，但凡影响模型加载、前向或计时的代码改动均留在仓内并保留清晰 diff。

**已知兼容点提示（供 agent 自查，具体实现由 agent 自主决定）**：
- `E003/baseline_entry.py:13` 仍指向改名前的 `fourier-llava` 目录（现为 `E002-llava-fourier-budget-sweep`）；
- `E002/protocol.py:37` 直接覆写 `HF_DATASETS_CACHE` 为 `cache/fourier-llava-arrow-v2`（`gpu41` 实际在 `cache/hf-datasets`）；
- `E002/page_probe.py` 在 `single` 分支跳过了 `torch.profiler` 的 SDPA 内核捕获与 `verify_kv` 设备校验；
- `E003/baseline_entry.py:45` 与 `profile_baselines.py` 硬编码了双卡 `turing-pair` / `sm_75` 校验；`E002/measure.py` 的 `segments` 钩子默认找 `mm_projector`，尚未适配 `MQT`（`query_abstractor`）、`TokenPacker`、`VisionZip`、`CDPruner`。

沿实际启动入口核对上述路径、物理 GPU 与 CPU 绑核（`gpu41` 有 `taskset`）及各臂前向/显存统计；在已授权范围内自主修复工程问题并重跑受影响的短测，若修复会改变比较条件或计时口径，再请研究者决定。

## 4. 执行阶段与待授权边界

1. **Stage 0（0 GPU，15–25 分钟）**：补齐 26.4 GiB 权重与小文件（SHA-256 校验），落盘单卡测速脚本。
2. **Stage 1（单卡 Smoke，预计 5 分钟）**：各臂先跑 `probe`，再用 1 预热 + 3 正式短跑走通 `continuous / clean / segments`，核对实际输入、输出长度及分段记录。
3. **Stage 2（双卡跨 NUMA 并行正式测速，25–35 分钟 / 合计 ≤ 1.2 GPU·h）**：E002、E003 各占 1 张干净 3090（硬上限 2.0 GPU·h）；显式传入正式重复数 100，汇总时逐臂、逐模式、逐输出长度核对计数。
4. **Stage 3（回写覆盖）**：原始记录存 `gpu41:~/vtc-runs/fourier-llava/single-3090-latency-<utc>/`，轻量汇总同步回仓库并**直接覆盖 E002 / E003 效率主表与结论**。

## 2026-12-09 执行收尾

Stage 1 在单张 3090 上通过。Stage 2 的 E002 固定 GPU 0，E003 固定 GPU 4。两组跨 NUMA 调度，按臂、模式、输出长度保存完整组合。占卡只停受影响的组，已验收组合续跑时跳过。研究者解除时长上限，保持每组合 20 次预热与 100 次记录。

同卡对照中，前置 CUDA profiler 使 16-token 与 64-token 延迟分别增加约 21–24% 与 25–26%。相关组合使用同卡独立探针后重测。最终 66 个组合通过输入、计数、贪心前缀及占卡校验，两类残差与四段中位数经人工复核。[E002 单卡主表](../../experiments/E002-llava-fourier-budget-sweep/REPORT.md) · [E003 单卡主表](../../experiments/E003-llava-baseline-comparison/REPORT.md)
