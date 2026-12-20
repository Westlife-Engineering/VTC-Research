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

原路径等条件复跑将标签改为 `eager-b1`，加 `--mode eager`。两个作业均包含证据核查、路径重建和结果对比。诊断吞吐仅用于规划作业。5 个 CPU 测试覆盖输入重绑定、EOS、位置、原路径回退和差异捕获，真实 GPU 等价性与资源比较待查。
