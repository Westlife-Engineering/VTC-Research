# gpu39 四基线短跑验收

2026-12-05 16:29（台北）· Tier 3 · `small-scale-eval-done` · 最近运行 `passed`。四个新臂、Vanilla 和 Fourier F144 共 12/12 个单元通过。工作在 gpu39 的 `codex/fourier-llava-2080ti` 分支，上一轮 Fourier 基线已提交为 `e1c353d92dc16e86963f13e46279464b261e8a6a`。本轮计划与脚本在服务器工作树交接。

| 臂 | 实测视觉 token | 原生质量记录 | 质量物理卡 | 计时物理卡 | 单页峰值分配 GiB，逻辑卡 0 / 1 |
| --- | ---: | ---: | --- | --- | ---: |
| MQT-LLaVA | 144 | 25 | 0,1 | 0,1 | 7.28 / 6.20 |
| TokenPacker | 144 | 25 | 2,3 | 2,3 | 7.33 / 6.20 |
| VisionZip | 144 | 25 | 5,6 | 5,6 | 7.46 / 6.20 |
| CDPruner | 144 | 25 | 7,8 | 7,8 | 7.77 / 6.20 |
| Vanilla | 576 | 25 | 5,6 | 2,3 | 7.56 / 6.41 |
| Fourier F144 | 144 | 25 | 7,8 | 0,1 | 7.30 / 6.20 |

质量为 GQA、ScienceQA-IMG、OCRBench、DocVQA validation 各前 5 题，以及 RefCOCO validation 分块 000 的前 5 条表达式。六臂共 150 条原生评测记录，100 条来自四个新臂，所有答复非空。对每一库核对题号、目标、RGB、模型像素、提示、掩码与生成上限的指纹，六臂均相同。也按题号对照了上一轮已验收的全量 Vanilla 和 F144 原生样本，50/50 条参考答案与过滤后输出完全一致。对账从旧运行各单元的 `done.json` 与 RefCOCO 的 `completed → accepted.json` 定位原始文件。

同页计时使用 DocVQA question ID 56438，六臂的提示与像素指纹相同。实际语言模型 prefill 长度为 Vanilla 637，其余 205。所有臂以 FP16/SDPA 验证首次有限 logits、32 层双卡 KV、缓存 decode 及 1/16/64 token 的贪心前缀。表中显存是最终短跑 `profile.json` 内两卡的 PyTorch peak allocated，单位 GiB。短跑选择了不同物理卡对，时间输出用于检查计时入口。正式比较用同一固定卡对、20 次预热和 100 次记录。

## 修正与执行边界

- CDPruner 初试加载成功，在旧版 Transformers 的 CLIP 文本 attention mask 构造处遇到 half 溢出。将默认 dtype 临时提升限定于 FP32 CLIP 文本塔调用，退出恢复。DPP 累加沿用 kernel dtype。复测通过全部五库、同页计时，最终调度再次通过。
- RefCOCO 按臂并行，同一臂按分块串行，可逐块复用已通过产物。调度选取下一空闲臂的 CPU 验证通过。正式计时要求固定两个卡号、串行六臂，续跑签名带实际 UUID。
- 已复用 gpu39 的 CUDA、Python、评测框架、模型与任务缓存。新增固定版本公开源码和 5 个原版 CLIP tokenizer 小文件，模型权重均从既有本地快照加载。
- 验收时 `/home` 可用约 52 GiB，运行器持续保留 30 GiB 底线。完整五库与固定卡对正式测速仍待执行。ScienceQA-IMG 沿用上一轮正式协议，Vanilla 与论文的 +2.66 pp 差异仍单列。

## 证据与交接

- 最终运行根目录 `~/vtc-runs/fourier-llava-baselines/short-20261205-final/`。先查 `dispatcher.log`、`summary.json` 和 `paired-summary.json`。各臂的 `done.json` 指向数字时间戳目录、命令、卡号、UUID 与原生 `run.log`。
- CDPruner 首次失败在同级 `short-20261205/cdpruner/`，首轮修复复测在 `short-20261205-cd-fixed/cdpruner/`。
- [接入计划](PLAN.md) · [CI 执行手册](README.md) · [上一轮完整结果](../E002-llava-fourier-budget-sweep/RUN-REPORT-GPU39.md)
