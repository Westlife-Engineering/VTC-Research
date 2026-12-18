# E006 追加研究复验与数据字典

[入口](README.md) · [100 项索引](INDEX.md) · [原 64 项复验](../RUNBOOK.md) · [资源和失败记录](RESOURCES.md) · [逐轮审核](REVIEW.md)

以下只读核验已测结果，不启动调度或 GPU 任务。请保留 `-B`，不要用会关闭断言的 `-O`。

## 1　从主分支快速核对结论

从仓库根目录执行。只需 Python 3.10 及以上的标准库，无需模型、数据集或服务器账户。

~~~bash
X=topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension
python3 -B "$X/verify_archive.py"
~~~

脚本核对[主分支清单](archive.csv)、100 项索引和[追加运行登记](results/run_index.csv)，再从随仓表格重建 422 行比较表、30 项共同对照和 28 个产品的差值并逐字节比对。另核验同分 AP、双向转移、重抽胜次、P25 中点、资源总数和原计划 64 项。具体覆盖见[归档说明](ARCHIVE.md)。

如同时拥有 gpu41 原始工作树，可在上述命令后加 `--full "$HOME/VTC-Research-routing-E006/topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/extension"`，加核原目录和追加运行的配置及验收文件。此步骤不读取完整逐图证据包。下文第 2 至 5 节只适用于保留了原始文件和重型数据的 gpu41 工作树，长命令在独立 tmux 窗口中依次执行，避免复验锁冲突。

### 读表

| 文件 | 行与单位 |
|---|---|
| [fixed.csv](results/overview/fixed.csv) | 418 个已有参照及 4 个 P61 候选。kind 区分固定压缩、未压缩、直接视觉评分及按图选择。rows 是送入语言模型的视觉行数。control24、extra6 表示共同对照成员 |
| [envelopes.csv](results/overview/envelopes.csv) | 每库、每指标分别取最强对手。criterion 为 1 的指标进入判据。误报以小为优。分数以 0–1 存储，正文差值乘 100 为百分点 |
| [每库](results/overview/choice/endpoints.csv)和[每产品](results/overview/choice/products.csv) | 34 个候选与对照 × 3 库或 28 产品。micro 为微小异常检出，fp 为正常误报，tp 为全部异常检出。AUROC 与 AP 按产品等权 |
| [配对差](results/overview/choice/paired.csv)和[双向转移](results/overview/choice/transfers.csv) | 差为候选减参照。only_choice、only_reference、both、neither 依次为仅候选报警、仅参照报警、都报、都不报。normal 行前一项意味着更多误报。micro 包含在 anomaly 中 |
| [重抽失败](results/overview/failures.csv)与[分支](results/overview/branch_totals.csv) | 每个库各 2,000 抽。失败组合互斥。L、U、B 的 added、dropped 按同图相对 AP192 的实际阈值比较。分支内的总检出不能当成匹配因果差 |
| [16 组比较](results/overview/panels.csv)和[峰值](results/overview/peaks.csv) | 原 24 项与公共 30 项分列。公共胜次要求一个库内同抽胜完 30 项，再取三库最低。前两组是早先入选集合的再核，不能与后面完整网格直接比较通过率 |
| [逐轮](results/overview/rounds.csv)和[时序](results/overview/chronology.csv) | stage 与 REVIEW 对应。report、protocol、data 从 extension 起算。local_manifest 从仓库根起算。时序来自原机退出码文件的修改时间，复制后时间戳可能改变 |

## 2　服务器、版本与证据入口

可先用 `tmux new-session -s e006-readback` 进入一个新的独立窗口。在窗口内重新执行以下初始化。每节沿用这里的变量。`runtime.sh` 将可见 GPU 清空并关闭联网取模。

~~~bash
cd ~/VTC-Research-routing-E006
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
export X="$E6/extension" XR="$R/extension"
export CHECK_TMP="$(mktemp -d /tmp/e006-readback.XXXXXXXX)"
cd "$X"
test -z "$CUDA_VISIBLE_DEVICES"
"$PY" -B "$E6/verification/archived.py" check
"$PY" -B "$E6/verification/archived.py" history
"$PY" -B freeze.py
~~~

[归档校验](../verification/archived.py)核查计划祖先、根树、锁定设计文件、原归档和代码快照。原始执行签名为 `7a0002edb7524cdd6554b8ee4c8841e630c15904ed5ff7d94d44a4e2c51fe59b`，F155 签名为 `082c298839c0f145fc23753b0698f228fa0674d445b987ae46aced7a23239a91`。`freeze.py` 不加选项只复核现有签名。模型、数据、预处理、评测器、Python 包与 GPU 的原始来源见[执行清单](../results/execution.json)、[专家资产](../experts/assets.json)和[实现](../IMPLEMENTATION.md)。

- `$PY` 为 Python 3.10.18 的实验环境。Qwen2.5-VL-7B-Instruct `cc594898137f460bfe9f0759e9844b3ce807cfb5`，Torch 2.4.1+cu121，Transformers 4.49.0，B1 BF16 SDPA。`$R/expert/isolated` 提供 sklearn 与绘图依赖。`$TP` 为工具解释器。
- `$R` 为本树 `.tmp/e006`。`runs/` 存各次运行的签收、分片和逐图记录。`$XR` 保存各轮执行与复验日志。`$R/tmp/rounds/<stage>/manifest.csv` 列出按轮冻结的结果文件、字节和 SHA-256。E005 的 `$H5` 与更早的 `$E005_HISTORY` 仅供读取。
- `operations/control.py run` 是既有实验脚本的进程内入口，会输出执行时的授权快照。仅按下列复验子命令使用。历史的 watch、adopt、seal、首次生产或重排任务不属于收尾复验。

## 3　从逐图分数重建首选和主要结论

~~~bash
cd "$X/operations"
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B -u control.py run choice.py --verify
"$PY" -B -u control.py run precision_check.py --verify
"$PY" -B -u control.py run bottlenecks.py --verify
"$PY" -B -u verify_examples.py --verify
"$TP" -B choice_tables.py --verify
"$TP" -B compare_results.py --verify
"$PY" -B overview_charts.py --verify
"$TP" -B round_index.py --verify
~~~

[choice.py](operations/choice.py)复核 P61 的 160510、160690、36231、36096，使用原分派、原校准和测试图逐图恢复回答，与对照同抽重校准，并用独立指标函数交叉检验。应核回 102 个库级结果、952 个产品结果、896 行配对比较、60 行动作分布和 1,080 行双向变化。[precision_check.py](operations/precision_check.py)按同分组用有理数重算 KSDD2 AP。[bottlenecks.py](operations/bottlenecks.py)还读回 P25 RSW09 的已测重抽。首选最低胜次应为原 24 项 1,290，公共 30 项 1,245，单独 AP192 为 1,961。

[verify_examples.py](operations/verify_examples.py)从 P25 的原始分片提取四个设定 × 16 个门限状态，核对 P61 的两组 18 点窗及公共交集。后四条汇总、绘图和索引命令用 `--verify` 比较原文件。所有调用按既定位置读回，无新参数选择。若需追到原生分片，可查 [P61 的扫描](peak_prefix/SCAN.md)、[码本和重抽](peak_prefix/INDEX.md)、[结果复验](peak_prefix/API.md)，以及 [P25 的签名与命令](residual_scale/API.md)、[切换](residual_scale/SWITCH.md)、[代表点](residual_scale/WITNESS.md)。历史生产说明里只选复核操作。

## 4　原 64 项、因素表和早期读出

[原 64 项](../RUNBOOK.md)还提供原始回放与重建、单图核验和独立核分。以下进入追加目录核回 [F155](FACTOR_RESULTS.md)。统计、机制和三库独立核分分开运行。单库诊断可只取相应 dataset。

~~~bash
cd "$X"
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
for dataset in VisA MVTec KSDD2; do
    "$PY" -B stages.py test "$dataset" --verify
    "$PY" -B operations/control.py run factor_statistics.py statistics "$dataset" --verify
    "$PY" -B operations/control.py run factor_statistics.py mechanisms "$dataset" --verify
    "$PY" -B operations/control.py run cross_audit.py factor "$dataset"
done
"$PY" -B factor_release.py --verify
"$PY" -B factor_charts.py --verify
~~~

P1、P2、P3 及几何、异常图和匹配读出的复验入口如下。命令用于原机已有的封存产物。几何段只比较正常图选序。`--audit` 和 `--mode audit` 只核分。三种 assess 脚本另有 `--mode tables --verify`，从已签收的重抽重建表格。密集重算的结果先后依赖历史分片。

~~~bash
cd "$X"
export PYTHONPATH="$R/expert/isolated:$X:$X/adaptive:$X/context:$PYTHONPATH"
"$PY" -B scales/probe.py --verify --workers 8
"$PY" -B cross_audit.py adaptive
for dataset in VisA MVTec KSDD2; do
    "$PY" -B adaptive/policy_statistics.py "$dataset" --verify
    "$PY" -B context/context_stats.py "$dataset" --verify
    "$PY" -B context/context_stats.py "$dataset" --audit
    "$PY" -B severity/analysis.py "$dataset" --verify
    "$PY" -B severity/analysis.py "$dataset" --paired --verify
    "$PY" -B severity/analysis.py "$dataset" --audit
    for script in map_shape/assess_map.py elastic/assess_elastic.py matched/assess_matched.py; do
        "$PY" -B "$script" "$dataset" --verify --workers 8
        "$PY" -B "$script" "$dataset" --mode audit --workers 8
    done
done
~~~

其他轮次从[逐轮索引](INDEX.md)找到各自设计、结果与 data 目录。原生位图和压缩重抽的读取约定见[存储说明](operations/COMPACT_DRAWS.md)。[P17](site_intervention/RESULTS.md)、[P19](spatial_coverage/API.md)及 [P25](residual_scale/API.md) 的固定动作来自独立推理。已复用端点的回放无需重启推理。

## 5　证据、资源和工作树验收

~~~bash
cd "$X/operations"
"$TP" -B gpu_ledger.py --output "$CHECK_TMP/gpu"
"$TP" -B verify_release.py --compare "$CHECK_TMP/gpu"
"$TP" -B cpu_receipts.py --verify
ionice -c 3 nice -n 16 "$TP" -B -u evidence_audit.py --workers 3
"$TP" -B check_overview.py --mode packets --verify
ionice -c 3 nice -n 16 "$TP" -B -u source_inventory.py \
    --out "$CHECK_TMP/tree" --verify "$X/results/overview/inventory"
"$TP" -B check_overview.py --mode copies --verify
"$TP" -B check_overview.py --verify
cd "$ROOT"
"$TP" -B tools/build_index.py --check
"$TP" -B tools/validate_repository.py
git diff --check
~~~

- [资源核对](operations/gpu_ledger.py)按进程和逐卡并集两种口径重算，与已存表比对时仅略过生成时间。[释放核查](operations/verify_release.py)检查所有队列、GPU 身份及当前 E006 计算上下文，不修改占卡状态。
- [逐包核查](operations/evidence_audit.py)优先复用与 manifest 哈希一致且零失败的全读回执。**要求重新全读时加 `--full`**，将读取约 702 GB 的包内条目。`cpu_receipts.py --full --verify` 可独立重读 CPU 计时记录。两者只在 `$XR/closeout/` 更新复验缓存。不要把快速复用称作再次全读。
- [目录核查](operations/source_inventory.py)从头扫描每个源文件，包括 CSV 的完整行、列数和摘要，四张输出表须逐字节相同。`--out` 指向全新目录。重复一轮先重新生成 `CHECK_TMP`。最后的 [check_overview.py](operations/check_overview.py) 交叉检查数值、重复内容的轮内定位、100 项索引、32 个补表、图表格式、[总览文件摘要](results/overview/manifest.csv)和目录覆盖。
- 本次复验保留 `$XR/operations/` 下的 `archive-final-01`、`runbook-verify-01`、`catalog-final-02`、`evidence-read-01`、`evidence-P25-01`、`evidence-final-01` 等日志与退出码。首次全读包含 P25 之前的 100 包及最后单独读回的 P25，集中验收按 101 份回执逐一核对。目录与内容校验的结果见[资源与完整性记录](RESOURCES.md)。
