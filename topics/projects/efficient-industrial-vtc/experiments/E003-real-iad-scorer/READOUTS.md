# E003 S0 的直接检测与简单视觉读出

依据 [E003 计划 §3、§4](PLAN.md)及[共用问答协议 §2–3](../MLLM-EVALUATION.md)。三种打分头已完成 [Real-IAD 训练](REPORT.md)。[逐轮曲线](CURVES.md)里的图级指标用每图最大格分数和固定零阈值，衡量本轮设计验证组上的分类与排序。[E002](../E002-defect-context/REPORT.md) 另测了压缩输入给冻结 7B 后的实际回答。

下文保留后续直接检测、独立阈值校准和线性探针的接口。完整对照属 §3，未纳入 §4 的本轮训练验收。这套接口只通过 CPU 合成样本检查。最高分、前 1% 均值和峰值象限另经[合成噪声图 7B 接口复验](../E001-lightweight-routing/CHECKS.md#接续检查直接读出)。没有这组真实数据对照就无法判断 7B 在相同视觉输入上相对直接检测的增益。

先用已核验的 `Sources`、宿主 SHA-256、检查点 SHA-256 和实际 `Grid` 建立 `ReadoutRun`。宿主和检查点摘要取自冻结运行记录。视角、实物、源图与视角元数据由 `ViewKey.of(view)` 绑定。校准、设计、训练视角分别使用执行前登记的有序 ID 清单。读出和模型摘要需由相应阶段独立登记，评估时从登记记录读取。以随待验结果传来的摘要当作登记值会失去校验作用。

## 直接检测

在原图的完整 merger 网格上调用 `logits = head(rows, run.grid)`，交给 `direct_scores(sources, run, view, logits)`。返回最大值与最高 ceil(0.01 × 格数) 个原始 logit 的 FP64 均值。一张图登记一条分数，供跨问题共用。

`calibrate(sources, run, calibration_ids, calibration_scores)` 只接受已核正常件的校准视角。两种分数各取升序第 ceil(0.95 × n) 小值，记录校准分数、恰等数和超阈数。用 `calibration_sha256` 和 `direct_cohort_sha256` 分别登记校准产物及设计分数摘要。`evaluate_direct(sources, run, design_ids, design_scores, calibration, calibration_ids=..., expected_calibration_sha256=..., expected_design_sha256=...)` 与独立校准清单、模型和源数据对账，严格大于固定阈值才报警。

逐视角行保留实物 ID、分组 ID、类别、可见性、分数、报警与恰等标记。汇总含 TP、FP、TN、FN、召回、误报率、正常件与不可见异常视角的误报分母、AP 及 AUROC。可见异常为正，已核不可见视角和正常件为负。AP 按同分组计算非插值精确率均值，AUROC 给正负同分对半分。无正样本时 AP 缺项，正负任一缺席时 AUROC 缺项。与 Full、短输入 7B 并表时，使用同一视角清单，语言两臂依共用协议共享 Full 独立校准分阈值。另登记各读出的取分成本。

## 同一选集的象限与探针

给每个压缩保留档单独建立 `SelectionArm(run, divisor)`。设计视角可从已核摘要的 [E003 宿主输出](s0/e001.py)中按图和保留档取 detail 行。先核对同图跨题的视觉摘要和选集，再用 `HostSelection.from_result(view, arm, result)` 校验视角、实际网格、保留数、原序行号和选格摘要。训练视角可从已核训练侧完整 merger 特征与实际 S0 选格登记 `HostSelection(ViewKey.of(view), arm, host_tensor_sha256(rows), tuple(keep.tolist()))`。该步骤只需要视觉特征与选行，无需运行语言生成。

`visual_readout(sources, host_selection, rows, logits)` 校验 BF16 完整视觉特征摘要与相同预算下从 logits 重建的选集。设计视角必须提供宿主记录的最高格象限并通过核对。训练视角可只登记完整特征和选格。选集中最高分格按其中心判象限，并列依原行号，恰在中线时归下侧或右侧。正常或不可见图的“无可见缺陷”由另行冻结的报警规则给出。象限真值和入题资格仍按原图掩码判定。读出同时保存选中行的均值。用 `visual_cohort_sha256` 分别登记训练与设计读出清单的摘要。

`ProbePlan` 固定单个任务、词表、训练视角顺序、训练读出与标签摘要。不同结构问题分别冻结目标与词表。`ProbeLabel(ViewKey.of(view), label, annotation_sha256)` 绑定已审核的原始标注证据摘要，缺标时两个字段都填 `None`。使用 `label_cohort_sha256(target, labels)` 登记标签。用 `fit_probe(sources, plan, training_readouts, labels)` 拟合固定词表的独热线性读出。目标为带单位 L2 惩罚的最小二乘，截距免惩罚，求解使用薄 SVD。记录实际用标的视角与实物、各类别样本数和缺标数。词表任一项没有训练标签时，探针记缺。

先用 `probe_sha256` 登记拟合产物，再用 `predict_probe(sources, plan, design_ids, design_readouts, probe, expected_probe_sha256=..., expected_readouts_sha256=...)` 复核产物、原训练身份及设计读出。返回按词表排序的原始分与标签，最高分并列取词表前项，缺项时返回空值。接口只接收现成记录，当前角色限训练、校准与设计。真实接入与正式配对统计仍依照共用协议。

## CPU 检查

在 E003 目录运行，单线程且隐藏 CUDA。测试输入由代码生成。

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$HOME/vtc-envs/block-local-official/s2prune/bin/python" -B -m unittest discover -s tests -v
```
