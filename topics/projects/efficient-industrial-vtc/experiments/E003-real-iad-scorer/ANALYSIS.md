# Real-IAD S0 设计组结果分析

分析入口读取 [S0 执行约定](S0-LOCK.md) 锁定的 512 张设计图和三头同步续训的证据。所有实测数字的证据类型均为 `local-measurement`，结论范围限于参与选模的设计组。

第 1–20 轮每轮验证，随后在各十轮块末验证。原训练 BCE 下降规则使三头续训至第 140 轮，该轮的原决策仍请求继续。研究者在本次运行中修订停训和选模依据，以验证 BCE 的转折判停，按全部实测验证点的最低 BCE 选权重，并列取更早轮。训练 BCE 仅用于调整验证间隔。按修订判据回看，第 20 轮首次满足停止条件。三头最终均选第 4 轮，逐格、局部和全图头的最低设计集 BCE 分别为 0.145439、0.127950、0.144433。实际末轮为第 140 轮。原决策链和原召回率选模用于追溯运行及检查选模敏感性。

## 生成

在 gpu41 的 E003 目录运行。由执行记录独立取得 `formal/final.json` 的 SHA-256，并将下方 `S0_FINAL_SHA` 设为该值。验证 BCE 终止记录引用末轮原训练决策的摘要。分析入口复算原决策链，并核验新终止记录中验证曲线、选中权重和 GPU 重载复算的证据。旧版终止记录仍可用于复现旧版报告。数据锁沿用 [S0-LOCK.md](S0-LOCK.md#实验前核验) 的冻结摘要。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PYTHONPATH:$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated"
export MPLCONFIGDIR="$S0_RUNS/tmp-reports/.matplotlib"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
taskset -c 120-122 "$PY" -B -m analysis4096 \
  --runs "$S0_RUNS" \
  --data-lock-sha256 3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf \
  --final-sha256 "${S0_FINAL_SHA:?set the independently recorded final digest}" \
  --name s0-formal-analysis
```

结果写入新目录 `$S0_RUNS/tmp-reports/s0-formal-analysis/`。CSV 单文件小于 1 MB，超出时用带连续编号的分卷保存。文件仅含汇总、度量、来源摘要和矢量图。数据清单、原始分数、逐图预测和权重保留在执行端。

## 指标与证据

| 文件 | 内容 |
| --- | --- |
| `training.csv`、`validation.csv` | 全程逐轮训练 BCE、步数、末步学习率、训练用时与显存。验证仅记录主 20 轮的逐轮结果、随后每十轮块末的实测 BCE、格级 AP/AUROC、两档平均选模分、设计验证耗时与 FP32 logits SHA-256。Token Norm 的格级检测行没有轮号。 |
| `image_maxima.csv` | 正常件的逐图最高格分数的样本数、均值、极值及 P25/P50/P75/P90/P95/P99。不可见异常单列。学习头使用 logits，Token Norm 使用 L2 范数。 |
| `retention_macro.csv`、`retention_category.csv` | 每次真实验证和两参考方法在 72/576、192/576 行预算下的命中率、缺陷格召回率及图、实物、类别、缺陷格分母。 |
| `selections.csv` | 最低验证 BCE（`validation_best`）、第 8 轮、第 20 轮、共同末轮和原召回率最优（`primary_best` 限于前 20 轮，`cumulative_best` 涵盖全部实测点）。`selection_basis` 记录选取规则。原规则按两档宏召回的算术平均选最佳，并列取更早轮。角色重合时保留各角色下的同轮结果。 |
| `paired_macro_*.csv`、`paired_category_*.csv` | 各角色三头之间与相对 Uniform、Token Norm 的配对结果，另含两个固定参考方法的对比。以最低验证 BCE 权重分别对比同头的两个预指定轮次、两个原召回率最优权重和共同末轮。保留原各轮之间的对照。对比分数为左臂减右臂，两侧转移均保留。 |
| `block_resources.csv`、`total_resources.csv`、`decisions.csv` | 已提交优化更新的时长、吞吐和峰值，验证推理与 CPU 评估分计，检查点重载复算、参考对照计算与各次启动的缓存读取另计。块表另含训练正负格数、正类权重、首末更新损失、最大裁剪前梯度、前后各五轮 BCE、相对下降和触发结果。`decisions.csv` 保留原训练 BCE 决策序列。 |
| `evidence.json` | 控制器、训练及分析源码、最终决策、逐块运行记录、设计目录、固定训练/验证缓存和各输出的 SHA-256。记录检查点角色对应的轮次。`validation_final` 给出实际停止轮、按修订判据回看的首次满足轮、原末轮训练决策及其摘要、终止核验器与 GPU 重载证据，以及各头最低设计集 BCE、对应权重、logits 和摘要文件的 SHA-256。 |

格级 AP/AUROC 使用 [VALIDATION.md](VALIDATION.md#逐轮指标) 的设计组池化阈值定义。Uniform 只确定固定位置，因此格级 AP/AUROC 和最高分统计留空。每张可见异常图至少保留一个缺陷格即命中。图级格召回等于保留缺陷格数除以该图缺陷格总数。两率分别在类内按图平均，再在有效品类间等权平均。表中缺陷格分子、分母用于核对规模。微小切片取原始同视角 1024² PNG 中大于零的像素，面积占比严格小于 0.25%。切片中缺样品类仍有分母为零的记录，其值留空。

配对固定所有方法的图集和留存预算。按品类从该切片的实物中有放回抽取原有的实物数，每个抽中的实物携带切片内所属视角，在每次复样中对各方法使用相同实物和权重。正式设计集每个精确重复连通组最多一图。每个切片用 NumPy PCG64 种子 42 生成 2,000 次分层重抽样，对有样品类重复使用同一组抽样。分别对命中率差与格召回率差取第 2.5、97.5 百分位数。宏区间先按每次复样的类内均值算差，再对有效品类等权平均。含一个实物的类产生退化区间。空切片没有区间。命中转移报告仅左臂命中、仅右臂命中、两臂均命中和均未命中的图数。召回转移报告左臂多保留、少保留或同样多的图数。差值和区间使用比例，配对图以百分点显示。

最低验证 BCE 和原召回率最佳均用设计图选轮。实物复样固定训练结果和所选轮次，各区间描述单项读出在设计组内的抽样波动。第 8、20 和 140 轮为三头等更新数对照，此次三个最低验证 BCE 权重也具有相同更新数。此批分析的证据范围是设计组内部的掩码保留与格级打分。

`loss_curves.pdf` 左侧放大第 1–20 轮，右侧保留实际运行全程。空心标记指向最低实测验证 BCE，续训验证只绘实际测点。`validation_best_paired.pdf` 展示最低验证 BCE 检查点相对两种参考方法的配对效应。其余三幅图展示优化及块诊断、设计组验证指标、正常图最高分分位数。表中验证推理时间涵盖特征传输、打分和 CPU 分数回读，显存是段内 CUDA allocator 记录的 allocated 与 reserved 峰值。训练时间包含批取样、传输、前后向和优化更新，基准 CPU 评价、缓存读取、验证、恢复复算和系统作业耗时均有不同边界。

## CPU 校验

以下命令使用合成数据验证原停止链、新停止入口、并列早轮选模、续训块末验证、两个分组层级的配对和文件脱敏。新入口的测试替换终止核验器，检查核验失败或结果与选轮不一致时拒绝出表。其他测试篡改保存的 logits 和格级指标，检查完整性校验。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PYTHONPATH:$HOME/VTC-Research-routing-E006/.tmp/e006/expert/isolated"
export S0_REPORT_TEST_TMP="$S0_RUNS/tmp-reports"
export MPLCONFIGDIR="$S0_REPORT_TEST_TMP/.matplotlib"
mkdir -p "$S0_REPORT_TEST_TMP"
taskset -c 120-122 "$PY" -B -m unittest discover -s tests -p 'test_*analysis*.py' -v
```
