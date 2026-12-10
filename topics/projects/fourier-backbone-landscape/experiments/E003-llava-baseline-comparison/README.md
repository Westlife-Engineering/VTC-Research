---
experiment_id: "E003"
topic_id: "fourier-backbone-landscape"
title: "LLaVA 同预算多方法基线"
stage: "六臂评测与重评分已验收，单卡 RTX 3090 延迟已复核"
finding: "RefCOCO 主表采用标准 UNC val 与原图坐标，DocVQA 使用多参考 ANLS。"
next_step: "跨方法比较沿用已审计的评分口径。"
---

# E003 · LLaVA 同预算多方法基线

以同一底座、固定任务口径和配对检查比较六个臂。额外记录 benchmark 评分差异和正式测速。

[计划](PLAN.md) · [结果与验收](REPORT.md) · [评分审计](BENCHMARK-AUDIT-GPU39.md)

[E004 位置映射](../E004-refcoco-position-mapping/README.md)与[E005 预处理](../E005-scienceqa-preprocessing/README.md)共用本目录的 [诊断入口](diagnostics/launch.sh) 和 [原始验收记录](diagnostics/records/)。

## gpu39 四基线执行交接

工作目录为 `~/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison`。上一轮 Fourier-LLaVA 的历史服务器提交为 `e1c353d`。短跑证据见 [SMOKE-REPORT-GPU39.md](SMOKE-REPORT-GPU39.md)，协议见 [PLAN.md](PLAN.md)，全量运行的结果与记录见 [RUN-REPORT-GPU39.md](RUN-REPORT-GPU39.md)。模型、缓存与运行日志集中在 `~/vtc-assets` 和 `~/vtc-runs/other-algorithms-baselines`。

### 环境与入口

复用 `~/vtc-envs/fourier-llava/env/bin/python`，固定 Transformers 4.40.2、Torch 2.5.1+cu118、LLaVA `c121f0432da27facab705978f83c4ada465e46fd`、lmms-eval `9a895c4424b71c65745cf260c6a6b25b25c3e428`。已验收两份成品的精确 revision 见 `assets.py`。该脚本只准备固定提交的少量 Python 源码和 CDPruner 链路所需的 CLIP tokenizer。可用资产在 `~/vtc-assets/baseline-sources` 和现有模型缓存。

```bash
cd ~/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E003-llava-baseline-comparison
py="$HOME/vtc-envs/fourier-llava/env/bin/python"
out="$HOME/vtc-runs/other-algorithms-baselines"
"$py" -B -u assets.py
OMP_NUM_THREADS=2 "$py" -B -u cpu_check.py
"$py" -B -u run.py smoke --arms mqt tokenpacker visionzip cdpruner --parallel 4 --samples 5 --output "$out/smoke"
```

短跑在一轮里为每个选中臂分别运行五库前五题和同页计时。质量与测速各自保留原生日志。验收核对每题 ID 与原生样本文件、真实 LLM 输入长度、输入指纹及至少一次已验证的 FP16 KV。计时单元在固定 DocVQA 页 ID 56438 上验证完整 prefill、缓存 decode 和 1/16/64 新 token 的贪心前缀。输出 `done.json` 只在该单元验收通过后落盘。相同脚本和输入计划的已验收单元可续跑，失败日志留在数字时间戳 attempt 目录。

### 获得全量执行授权后

质量先跑 GQA 与两条公共锚点，按需要扩到五库。以下命令是交接用的执行入口。具体卡号、时限与并发按当轮授权替换。运行产物在仓外目录。

```bash
"$py" -B -u run.py quality --tasks gqa \
  --arms vanilla f144 mqt tokenpacker visionzip cdpruner \
  --parallel 5 --wait-minutes 20 --timeout-minutes 240 --output "$out/full-gqa"
"$py" -B -u run.py quality --tasks scienceqa_img ocrbench docvqa_val \
  --arms vanilla f144 mqt tokenpacker visionzip cdpruner \
  --parallel 5 --wait-minutes 20 --timeout-minutes 360 --output "$out/full-extensions"
"$py" -B -u run.py refcoco --arms mqt tokenpacker visionzip cdpruner \
  --parallel 4 --wait-minutes 20 --timeout-minutes 900 --output "$out/full-refcoco"
"$py" -B -u summarize.py "$out/full-gqa" "$out/full-extensions" "$out/full-refcoco" \
  --output "$out/paired-summary.json"
```

RefCOCO 复用 Fourier 已落盘的 36 个分块。单块验证可用 `--chunks 000`，恢复全量时去掉该参数并继续用相同 output。汇总器按分块比较同题指纹，并只在一个臂具备 36 个分块、25,080 条表达式时聚合。与已提交的 Vanilla 和 F144 历史 RefCOCO 分数对照前同步核查相同分块、原生提示和 scorer。需要做同入口复跑时，在 `--arms` 中加 `vanilla f144`。

正式效率固定同一对有序 RTX 2080 Ti，串行复跑所有臂，共用原有同步、持续 prefill 及无插桩端到端测量代码。例如：

```bash
"$py" -B -u run.py profile --arms vanilla f144 mqt tokenpacker visionzip cdpruner \
  --gpus 0 4 --parallel 1 --repeats 100 --timeout-minutes 240 --output "$out/formal-profile"
```

四种方法默认进入 LLM 144 token，Vanilla 为 576。VisionZip 固定 120+24。CDPruner 视觉与文本路径顺序执行，保留定义、负余弦和索引排序。TP 使用作者的算子与视觉特征提取，沿用已核的 LLaVA 单图拼接和 Llama 缓存。质量和效率以同协议为准。论文特有提示和额外预算按计划另做校准。

设备由脚本检查实际 compute processes、空闲显存及卡型。我们的进程之间两两不共用卡；质量单元可以落到带其他用户单个作业的卡上，测速单元只接受无他人进程的卡，规则见计划的「正式测速的搁置规则」。六臂质量评测在 10 张卡空闲时可同时运行 5 个进程。RefCOCO 以臂间并行，一个臂逐块续跑。四个新臂合计最多 4 个进程。每次 dispatcher 的时限覆盖整队列。要让同一臂并行跑多个分块，需另起 dispatcher 并用 `--chunks` 给出互不重叠的分块；续跑只认各自 `--output` 下的已验收记录，`--chunks` 对该 dispatcher 的所有臂生效，所以两臂的列表不同时应拆成单臂 dispatcher。正式测速的续跑签名包含选定卡对的 UUID。卡或磁盘受限时看 `dispatcher.log`、`summary.json` 和各次尝试的 `run.log`，由授权范围决定续跑。已验收短跑的原始输出及内嵌路径原位留档，路径见 [短跑报告](SMOKE-REPORT-GPU39.md)。

### 运行期核对

`audit/` 下的脚本不参与续跑签名。`audit_quality.py` 做新旧锚点逐题对账、六臂输入配对与原生重评分；`audit_refcoco.py` 核对 36 个分块的对齐并按表达式数加权聚合（`--root` 可列多个运行目录，分块由不同 dispatcher 跑出时合在一起核对）；`audit_profile.py` 核对测速窗口的独占性与统计；`inflight.py` 对仍在运行的单元逐题比对输入指纹与视觉长度；`anls_check.py` 用独立实现复算 DocVQA 的多参考 ANLS，并给出 lmms-eval 旧版计分 bug（issue #363）会得到的分数；`cotenancy.py` 统计各单元与他人在同一张卡上的时长。调度辅助在仓外 `~/vtc-runs/other-algorithms-baselines/launch/`：`supervise.sh`、`start.sh`、`watch.py`、`telemetry.py`、`restart_when_idle.sh`、`drain_dispatcher.sh`、`resplit_plan.py`、`tail_stage.sh`、`test_pairing.py`、`test_handoff.py`、`mem_peaks.py`；测速用的占位、交接、守卫与绑核脚本是 `hold_card.py`、`handover.py`、`profile_guard.py`、`cpu_pin.sh`。
