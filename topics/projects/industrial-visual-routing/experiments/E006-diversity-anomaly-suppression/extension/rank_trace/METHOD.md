# E006 PX2221 排序诊断

在 gpu41 上以 CPU 复算已签收的 KSDD2、VisA、MVTec 测试分数。分析单位为产品内的图像。宏平均对库内产品等权，KSDD2 只有 surface。模型、数据和已测配置沿用 [E006 签收记录](../../results/README.md)、[P9](../map_shape/RESULTS.md) 与 [P18](../risk_proxy/RESULTS.md)。

## 排序与归因

1. **MS1266** 使用 P9 的连续直接视觉分。P18 PX2221 先按同一信号的产品内标准化值做 `>= 2.25` 的分档。逐产品核对高档最低原分严格高于低档最高原分。
2. **MS1266_binary** 按此二值档位排序，两档各自整组并列。
3. **PX2221_high_first** 仍先把所有高档排在所有低档之前，在每档内按该图实际选格后的原答分排序。排序键为 `(高档, 原答分)`，档内完全同分保留并列。转换成整数排名仅用于编码排序。
4. **PX2221** 直接按每张图的原答分排序，允许两档交错或同分。
5. 静态参照为 AP192、全量 D、DINO192、AnomalyDINO672 和 MS0924。所有方法使用同批图像与标签。

1→3 衡量固定档间次序时替换档内排序的变化。3→4 保留 PX2221 档内次序并恢复真实跨档比较。二者之和等于 1→4。该顺序是一种事后分解，不能推广为路由或回答机制的独立因果效应。

以降序分数的整组边界计算 AP。每个正例贡献其所在完整并列块末端的全局精确率，除以该产品的全部正例数。按高、低档正例分别累加后相加即总 AP，两档贡献使用共同分母且都受两档混排影响。AUROC 把正负样本对按正例档位与负例档位拆为 `ll`、`lh`、`hl`、`hh`，每对严格胜计一、同分计半，各项除以该产品全部正负对数。每个产品、每种方法独立用 scikit-learn 的 `average_precision_score` 和 `roc_auc_score` 核对，绝对容差为 1e-12。

前 10、50、110 位从整组同分的第一个名次判断纳入，边界块向后扩展至整个并列组。表中同时记录请求 K、实际分母、异常数、正常数和总阳性数。双向变化比较各方法含完整边界块的前 110 位真异常集合。案例按三条分解路径的实际集合变化取样，每个方向最多 5 图。进入案例优先目标名次靠前、原名次靠后，掉队异常优先目标名次靠后、原名次靠前。同名次按图 ID 排序。图 ID 与图像 SHA-256 可在原清单定位。

## 证据与复验

`proxy_replay.data`、`MAP.data`、`MAP.fields` 和原始 E006 `stage6.load_scores` 使用各自签收记录与矩阵哈希。逐图核对 ID、标签和记录顺序，两份追加矩阵的全部 64 个历史分数列与原始 E006 矩阵逐元素相等。逐图核对分档与产品低/高端点对应的实际选择，实际原答分等于所选历史列的分数。各产品的 P18 端点表与签收评估原表一致。实测和直接分的 AP/AUROC 与 P18、P9、E006 对应已签收分数表核对。

在 E006 工作树中执行。

```bash
cd topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression
source ./runtime.sh
cd "$E6/extension/rank_trace"
export PYTHONPATH="$R/expert/isolated:$PYTHONPATH"
"$PY" -B -m unittest -v test_trace_rank
"$PY" -B -u ../operations/control.py run trace_rank.py
"$PY" -B -u ../operations/control.py run trace_rank.py --verify
```

- [签收来源](results/provenance.csv)记录运行 ID、签收文件哈希和样本顺序哈希。原文件在 `$R/runs/<run>/accepted.json`。
- [产品档位](results/routing.csv)记录低/高端点、标签支持和选路哈希，[排序指标 · gpu41](results/README.md#f3957)记录分产品及宏平均 AP、AUROC 与各项贡献，[分解变化](results/changes.csv)记录三条路径的差值。
- [KSDD2 前 K](results/top_k.csv)、[前 110 位双向变化 · gpu41](results/README.md#f3960)、[逐图案例 · gpu41](results/README.md#f3955)包含完整排名块分母、双向异常图 ID 和可回查的证据字段。

本目录表值为 `local-measurement`，来自签收分数的 CPU 复算。gpu41 的 `$R/extension/rank_trace/run-01.log` 保留结果文件 SHA-256、正式复算和字节级校验的退出码。复算与 `--verify` 均为 0。五项合成测试覆盖整组同分、半权 AUROC、档间交错、边界并列和非法输入。
