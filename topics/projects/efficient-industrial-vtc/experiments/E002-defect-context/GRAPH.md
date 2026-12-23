# E002 逐题生成的 CUDA 图校验

[8 图先导与原始证据](PILOT.md) · [可选实现](diagnostics/graph_b1.py) · [宿主](../E001-lightweight-routing/ivt/model.py) · [E007 预填充](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/vision.py)

仅用于 E002 生成式诊断。每次给定一份视觉选集与一个问题，B1、BF16、SDPA、末位投影，完整重算 28 层提示和两个贪心解码步。CUDA 图固定张量形状与算子顺序。每次执行前将本题新收紧的嵌入、注意力掩码、三轴位置写入对应图的输入，重新生成全量 K 和 V，跨试验不复用注意力缓存。E001 时延测量独立使用原宿主路径。

冻结环境的 Transformers 4.49.0 在单个查询、全 1 二维掩码、短于滑窗上限时，经 `Qwen2_5_VLModel._update_causal_mask` 与 `AttentionMaskConverter._ignore_causal_mask_sdpa` 返回空解码掩码。这里在捕获前检查上述条件，解码时给同一模型传入 `None`，绕过捕获中对主机标量的读取。预填充保留 E007 的原掩码，解码沿用原 `DynamicCache` 拼接和最后文本位置加步偏移。

首个 EOS 后的推测步丢弃。第 3 个 ID 后仍未结束时，从预填充起按原路径生成。每种布局的前两次调用、布局不支持和可用显存不足时均走原路径。每次捕获预热一次，最多保留六份私有内存池，每次重放使用同一串行进程。按设备使用 22,000,000,000 字节设上限并预留余量，launcher 逐秒记录显存。试验结果次数只计调度要求的读出，资源另计额外重算和捕获开销。

## 验证门槛

先核验原 Uniform 快检作业、进程退出、校准摘要和全部答案收据。由原图逐题重建三种种子的干预清单。全部 2,805 次初测、2,256 次重放及 24 次重新编码逐个对比视觉行、输入、位置、首位完整词表摘要、选项值、生成 ID 和原始答案。任一不一致写 `output/mismatch.json` 并退出。须确实产生图重放并通过完整一致性与资源核查后才可用于正式诊断。

在 E002 目录设置空闲物理序号 `gpu`，每次使用单独的进程和标签。

```bash
source ../E003-real-iad-scorer/env.sh
cd "$E1"
pilot=20261220T162628Z-gpu41-ae9af2d4bc4e415ab88632dee24d2929
calibration=3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146
"$PY" -B -u -m real_eval.job "$gpu" E002 graph-b1 diagnostics.graph_b1 \
  --pilot-run "$pilot" --calibration-sha256 "$calibration"
```

原路径等条件复跑将标签改为 `eager-b1`，加 `--mode eager`。两个作业均包含证据核查、路径重建和结果对比。CPU 测试覆盖输入重绑定、EOS、位置、原路径回退和差异捕获。

## GPU 复算

`local-measurement`。gpu41 上同一张 RTX 3090（物理序号 1），先图后原路径，各一次。证据在 `$IVT_RUNS/E002/real-jobs/<作业>/`，核对 `exit.json` 和 `output/summary.json`。整次时长由 launcher 记录，包含模型初始化与校验，仅供安排离线计算。没有随机交错、正式时延重复或端到端压缩比较。

| 路径 | 作业 | 逐条完全相同 | 整次秒 | 仅读出秒 | 峰值设备字节 |
|---|---|---:|---:|---:|---:|
| CUDA 图 | `20261220T172646Z-gpu41-575e92c3334c4b40a9529807f5ad2984` | 5,085/5,085 | 634.23 | 581.97 | 18,657,509,376 |
| 原路径 | `20261220T173739Z-gpu41-872abbdf7d2248d98e97791cc22d28e3` | 5,085/5,085 | 753.21 | 700.60 | 17,751,539,712 |

图模式含 5,049 次图执行、36 次原路径准备、142 次捕获（47.74 秒）。图与原路径摘要 SHA-256 依次为 `775da4d85d0d9c24362418f783a825f25d8f027c1ab5980e86b8e89bac0a90da`、`363ddda73a2593157e0de502aa892f81b42b37f585f48a2e39df0e5bcf187402`。

正式使用需显式指定 `diagnostics.runner --verified-graph`。[适配器](diagnostics/accelerated.py) 核验上述 GPU 校验作业、退出状态、实现与宿主哈希、校准版本。每进程遇到新的题型、文本长度和视觉行数组合时，首次走图的结果再与原路径逐字段对照；每图的重新编码对照沿用原路径。单次汇总禁止混用图和无图作业。保留失败记录，结果出现差异或过显存门槛即拒收。

### 正式入口的第二次先导

`local-measurement`。在同卡运行 `real_eval.job 1 E002 pilot-g diagnostics.runner --scope quick --selectors uniform --verified-graph --calibration-sha256 "$calibration"`。作业 `20261220T175035Z-gpu41-38d8f3bc60d643f9a429d69e1bd3a7a9` 成功退出，峰值设备内存 18,657,509,376 字节。共 5,025 次图执行、36 次原路径准备，另有 24 次原路径重新编码和 18 种新布局的原路径额外校验。142 次捕获共用 47.52 秒。整次 640.85 秒。

[收据复算](EFFECTS.md) 使用 `$IVT_RUNS/E002/analysis/pilot-g.runs` 和 E001 的 `quick-v1-runs.txt`，参数 `--scope quick --selectors uniform --analysis effects`，输出 `pilot-g-comparison`。和原先导以同一版统计代码复算的 `u-proof-v3` 逐文件比较，6 份 JSONL 哈希相同，另 2 份 gzip 的压缩文件摘要不同，解压后逐字节相同。两份摘要的其余字段全部一致。E001 可核的 72 次初答无变化。通过范围仅为这批真实 Uniform 输入，三起点复验继续按布局核查。

| 文件 | SHA-256 |
|---|---|
| 作业 `exit.json` | `e4d437933ebd807199658802c6d450629b6811ec73905e815d3513dc37c335fe` |
| 作业 `output/summary.json` | `d56f9e0fa042268a556fd5786df8954efba4f4d80c3ea96198c28d3738c41c64` |
| `pilot-g-comparison/evidence.json` | `fcbfb26a9a83a8286f5c3b3c7ebe450eb69f4fb9bd2edad5e061e86813615ad1` |
| `u-proof-v3/evidence.json` | `e3600b55a6d79d13660ab3c72d2317cc2c0290e66a2501a26d44a606295d3c55` |
