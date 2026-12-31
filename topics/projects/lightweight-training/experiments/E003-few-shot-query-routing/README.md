---
experiment_id: E003
topic_id: lightweight-training
title: 多张正常图引导的待检图压缩与位置编码
stage: Tier 2 · 计划待审阅
finding: 待测。固定已训练的 Adapter，分开检验参考数量、特征关系与位置编码。
next_step: 核验 E001 题单和权重，先做双参考选格与固定选区的位置对照。
---

# E003 · 多张正常图引导的待检图压缩与位置编码

**当模型只能看待检图的 16 或 64 个视觉 token，多看一张正常样本，能不能帮它分清接缝和划痕？如果选中的内容完全相同，只改位置表达能否答得更准？**

[主计划](PLAN.md) · [方法与公式](METHODS.md) · [数据、训练与验收](PROTOCOL.md) · [课题状态](../../STATUS.md)

| 可以改变 | 始终固定 |
|---|---|
| Router 读取 1、2 张同机位正常图，条件满足再扩到 4 张 | LLM 始终收到首张正常图 A 的同一份 16 token 输入 |
| 哪些待检格进入 LLM，怎样告诉模型它们的位置 | 待检图单独计预算，保留原生 merger 输出，按原图顺序读入 |
| 共享训练权重下筛方法，等量再训练验证 | 冻结 Qwen2.5-VL-7B 的 ViT、merger 和 LLM |

以 [Wide 的实现][wide] 和 [E001 的训练对照][train] 为起点。[E002 的逐格参照实验][ad]提供假设。AD-Copilot 不参与 E003 的选格、训练和推理。暂不研究正常图压缩、多图预算调配或增加 LLM 图像槽。

## 父实验和可复用材料

当前 main 只有父实验早期计划。以下链接固定到已核对的 GitHub 成果提交。实现前从这些提交定位源码，在 E003 记录依赖方式、实际版本、运行清单和摘要。

| 材料 | 对应内容 |
|---|---|
| [E001 报告][report] · [原始汇总表][tables] | R4、X1、G1、Z8，计时与误报对照 |
| [E001 实现][host] · [训练配置][a2] | `Host.visual/pack`、`Adapter`、`make_slots`、A2-full |
| [E002 增量结果][ad] · [最后一轮][resume] | C8、O5–O7 的证据及反例。R1、R2 分开运行，未验证多参考合用 |

## 在 GPU41 复用 E001

在本目录执行 `bash with-e001.sh --check`。该[入口](with-e001.sh)核对 E001 工作树版本、模块路径和语法，不初始化 GPU。默认依赖 `~/VTC-Research-lt-e001`，也可用 `E001_TREE` 指定同一提交的独立工作树。E001 的 `lt` 包只读。新增实现放在 E003，用 `bash with-e001.sh -m 模块名` 调用（示意，unverified）。默认 CPU，仅透传显式指定的 `CUDA_VISIBLE_DEVICES`。运行输出根固定为 `~/vtc-runs/lightweight-training/E003-few-shot-query-routing`，避免写入父实验。

父实验运行产物与代码分开核验。缺题单时，根据 [基础制题][data]、[扩展与分层][ext] 在新目录重建，先核对工件角色和摘要。缺 A2-full 权重时按[小试协议](PROTOCOL.md)用 8 步临时 Adapter 计时，记录实际初始化。不把临时权重当成父基线，不在小试中自动启动 384 步训练。

2027-01-01 · Tier 2。E003 方法未实现，资源 requirements-listed，执行 not-run，最近运行 n/a。

[wide]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/routes_map.py
[train]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/ADAPTATION-FACTOR.md
[report]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/REPORT.md
[tables]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/results/README.md
[host]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/lt/host.py
[a2]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/configs/a2-controls.json
[ad]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/ROUTING.md
[resume]: https://github.com/Westlife-Engineering/VTC-Research/blob/e067169cfceca102b2476c29748781f6882bb2de/topics/projects/lightweight-training/experiments/E002-model-guided-routing/REPORT-RESUME.md
[data]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/DATA.md
[ext]: https://github.com/Westlife-Engineering/VTC-Research/blob/70ba7cca95057dcd2e529e8f83dc0f9a04570046/topics/projects/lightweight-training/experiments/E001-routing-adaptation/records/TRAIN-EXTENSION.md
