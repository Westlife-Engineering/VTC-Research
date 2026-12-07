# gpu41 · 按作者发布版本复现 Bifocal 和 S²Prune

**目标。** 在同一台 gpu41 的单张 RTX 3090 上，分别运行两份官方实现，用可公开本地打分的完整 split 对照论文对应行。两项研究各自绑定宿主、预算定义、预处理、prompt 和评分器。首批覆盖三个公开任务；论文整表涉及的其他基准列为扩展范围。当前任务授权为服务器只读核查和公开资料检索，执行里程碑 `not-run`。[资产清单](ASSETS.md) · [安装与运行命令](RUNBOOK.md)

## 先跑 Bifocal

采用 `EIT-NLP/Bifocal` 的 LLaVA-1.5-7B 发布路径。在 CLIP-L/14@336 的 576 个 patch 上做粗细粒度选择，作者插件走 batch 1、FP16 模型、LLM SDPA、`vicuna_v1` 模板，任务 YAML 提供生成参数。作者插件会取出 `until`，后续生成与解码依照模型 EOS 和生成上限停止。隔离环境安装原版 Llama decoder patch；每个预算启动独立进程，显式设置 `NPROC=1` 和单卡可见性。选卡只影响执行位置。[作者插件](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/models/llava_bifocal.py) · [预算实现](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/bifocal/config.py)

1. **作者 smoke。** 运行 `scripts/smoke.sh`，分别以 576 和 128 档读 RefCOCO testA 前八条表达式。检查补丁、原生多模态模型类和视觉塔、两份逐题输出。八题只验证推理链。
2. **第一批论文结果。** 两档分别跑完整 `ocrbench` 与 `refcoco_bbox_rec_testA`。576 为原模型；128 是前 16 层各 224 行、后 16 层各 32 行的层平均（作者代码定义，smoke 的默认日志不逐层打印长度）。OCRBench 用固定 scorer，完整 1,000 题的聚合值乘 1,000 转为论文分数。RefCOCO 由发布脚本将 1,975 个区域展开为 5,657 条表达式，以 Acc@IoU≥0.5 对表，保留原框解析、坐标定义和 image preprocess。样本键含 region 与 expression；同一区域可以有多条表达式。
3. **扩展。** 如扩复现范围，沿用同一套原始数据与脚本，再加 64、192 档，逐任务跑作者 `general` / `grounding` 组。VQAv2 test-dev 需 EvalAI 计分；只有相同任务全部齐全，才计算相应 Gen./REC 汇总。

| 论文定位与指标 | 原模型 576 | Bifocal 层平均 128 |
| --- | ---: | ---: |
| v2 表 1，OCRBench，总分 / 1000 | 314 | 262 |
| v2 表 2，RefCOCO testA，Acc@0.5（%） | 64.4 | 66.4 |

以上是 `primary-paper` 对账目标。留存有效样本数、原始预测、作者 scorer 输出、同题差值和结果相差多少。若存在差异，按权重、split/表达式、prompt、pad、框解析和评分器次序定位。历史 Fourier 评分修正可作单独诊断，本表始终保留作者协议原分。[原文 v2 表 1](https://arxiv.org/pdf/2610.18399v2#page=10) · [表 2](https://arxiv.org/pdf/2610.18399v2#page=11) · [RefCOCO 预处理与评分](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/refcoco/utils_rec.py) · [OCRBench 计分](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a863517758764b2da7be0b5649d68fa744ab73e6/lmms_eval/tasks/ocrbench/utils.py)

Bifocal v2 附录 H 表 10 在 TextVQA 上报告原模型和 128 档的峰值显存分别为 **13.5 和 13.4 GiB**，未披露 GPU 型号或数量。官方 smoke 固定单进程，正式脚本允许用 `NPROC` 设置进程数，默认按 `nvidia-smi -L` 枚举卡数。gpu41 计划显式固定一张 24 GiB 卡，实际峰值随任务记录。[论文附录 H 表 10](https://arxiv.org/pdf/2610.18399v2#page=28) · [官方 smoke](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/scripts/smoke.sh) · [正式启动脚本](https://github.com/EIT-NLP/Bifocal/blob/e50d76571ac933e641d8259f0f5e6c80953d9d85/scripts/eval.sh)

## 再跑 S²Prune

直接使用作者的 Qwen2.5-VL-7B-Instruct 加载器、`scripts/smoke_test.py` 与 `scripts/evaluate.py`。固定 672×672、576 个初始视觉 token、BF16、eager attention、seed 42。第一个语言层（Layer 0）读完整序列，随后物理删除未选 token；记录保留顺序、区域配额及 M-RoPE/缓存对齐。作者设置的生成上限为 smoke 16，正式评测 1,024。[发布配置](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/configs/qwen2_5_vl_7b.json) · [推理实现](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/qwen.py)

1. **作者测试。** 先跑 CPU allocator tests。再用单张图跑官方 smoke。四档预算 32 / 64 / 128 / 192 对应粗网格边长 4 / 5 / 8 / 9；检查每档实际数量、索引唯一性、顺序及生成完成。
2. **第一批论文结果。** 采用作者 README 示例，跑完整 MMBench 英文 dev、B=64、5×5，保留默认 prompt、贪心生成、图片解码与选项解析。检查英文 dev 全部 4,329 行都有记录，报告 `summary.json` 的 `accuracy_percent`，逐题核 `per_sample.csv` 的预算。Qwen-7B 表 1 对应 **84.6%**（`primary-paper`）。若不同，列实际差值与可能改变成绩的已观察差异。[原文表 1](https://arxiv.org/pdf/2609.01224v1#page=6) · [数据加载](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/data.py) · [评分实现](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/s2prune/metrics.py)
3. **扩展。** 同一英文 dev 可继续跑 32、128、192 档，再按作者支持的 split 准备其他任务。发布 CLI 只接受四个剪枝预算，原模型表行引用论文；若要产出本机 dense，另行实现并核对其输入和生成路径，单列来源。POPE 表 1 报 F1，效率表 3 报分类准确率。作者表 3 在单卡 RTX 5090 上测量，gpu41 产出的毫秒数标作 RTX 3090 本地结果。作者 `prefill_ms` 从准备完视觉输入以后开始计时。[评测与输出说明](https://github.com/yuanyuanjia71-spec/S2Prune/blob/de3e6d497bc03e286c29fd79a3e443d76864a140/docs/evaluation.md) · [效率表 3](https://arxiv.org/pdf/2609.01224v1#page=8)

## 如何验收

gpu41 按[后台调度与 CLI agent 交接](../../../../protocols/reproducibility.md#后台调度与-cli-agent-交接)衔接 smoke、全量评测和方法切换。出现论文分差时，按[四条复现方法](../../../../protocols/benchmark-evaluation.md#复现结果与论文有差异时)定位原因。

每次执行保存模型、数据、方法、评测器的 revision，Python/Torch/CUDA/驱动、卡 UUID、有效配置、真实命令、stdout/stderr、逐题预测和聚合输出。每个方法、预算及独立尝试使用独立输出目录；S²Prune 会按已存在 CSV 的样本 ID 跳过题目。按同一份输入清单检查遗漏、重复和指标分母。原始结果留在 gpu41，轻量摘要及证据哈希按仓库规范登记。若出错，记录失败命令、实际错误和对应来源；质量、峰值显存及耗时均以实际 Run 为准。[评测规范](../../../../protocols/benchmark-evaluation.md) · [复现规范](../../../../protocols/reproducibility.md)

**本轮决策（2026-12-08）。** 首轮使用作者发布的两个系统，替代之前拟在 gpu39 做 TRODO 四臂的顺序。当前的实际阻塞是 gpu41 无一张空闲 3090，且本次授权限于只读核查。执行时依项目流程先登记正式实验；对本次计划不设置人为墙钟、GPU·h 或新增磁盘上限。
