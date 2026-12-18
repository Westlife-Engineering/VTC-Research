# P17 数据与复验

[预设](PLAN.md) · [选格](SELECTORS.md) · [参考库](SUPPORT.md) · [逐图与机制](MEASURES.md) · [结果](RESULTS.md)

正式运行指纹 `047d00812c9288ec69d0ef927c9d0743c2a3bf5c9cd2317ead5b4ba0638a35c1`，统计指纹 `8056b461cfd9fa4f5bfc0c9b1c4c3c8834a4ced27eba2310ea13c47dacc09b9f`。时间、运行号和原始文件散列查 `$R/control/site-<阶段>-id` 指向的 `$R/runs/<运行号>/accepted.json`。图级索引保存样本的输入指纹、路径与摘要，键排序不代表分数行序。样本顺序取 `site_accept.load_scores(phase, ds, stamp)` 的第一个返回值。正常按整图留一，键附带 held。开发矩阵前后位置沿原开发样本顺序，含 16 张小试图各一次。

## 结果结构

- `results/support` 覆盖 KSDD2 开发及正常库。正常均值调整只解释机制，不改压缩模型的实际输出。
- `results/evaluation/<库>` 的 `index.csv` 把长表分片及原表签收件对应起来。可用 `gpu_reports/export_assess.py` 的 `read('P17', ds, key)` 还原。`quality`、`by_product`、`thresholds` 记录原 64 列及 56 个新臂。`_passes` 为原 VisA 筛选，微小检出严格增加、误报最多多 9、宏 AUROC 最多低 0.005。`_strict` 要求误报不增加、宏 AUROC 不降低。`same_epsilon` 指当臂与 AP192 同步取阈值偏移 −10⁻⁶、0、10⁻⁶ 时严格通过的种数，`cross_epsilon` 为双方独立偏移的九种组合。`omitted_strict` 指依次同删一个产品的通过次数。KSDD2 按全异常 AP 比较，微小计数只描述。`paired` 与 `interactions` 覆盖所有成对比较及差上差。`site_` 开头的表详见[机制表](MEASURES.md)。
- `results/curves` 是已签收结果的整理。`quality` 保留 AP192 和全部 56 臂，`contrasts` 保留每库 147 个对比各六项指标，`geometry`、`response` 和 `coverage` 以全库图像合并并按风险和真值切片。`mechanism_contrasts` 按组内臂差重列机制，`normal_reference` 逐产品。`ksdd2_witness` 和 `ksdd2_ap_influence` 固定检查两张历史反例。`sources` 提供引用路径与散列。
- 签收的 `site-assessment-<库>` 目录下有原表和完整重抽。`batches/00000/draws.npy` 的形状为 6 × 2,001 × 120，依次为微小检出、误报、全检出、宏 AUROC、宏 AP 和同 5% 误报率处微小召回。中间轴先列原样本，再列 2,000 次重抽。`summary.npy` 按产品 × 10 × 120 保存微小检出、误报、全检出、同 5% 误报下的微小及全检出、AUROC、AP、微小图数、正常图数和异常图数。产品与臂序列见 `accepted.json` 的 `categories` 与 `config.arms`。
- `site-{smoke,dev,normal-all,cal-<库>,test-<库>}` 的 `scores.npy` 均沿 `accepted.json` 的 `arms` 排列。留一仅 56 臂，其他 120 臂。原分为 Yes 对数概率减 No 对数概率。正常签收的 AP192 参照由 P1 给出。校准 `cuts.json` 在相应测试前冻结。

## 只读复算

从 E006 目录进入，在后台执行。先验证原始行与签收，再计算统计和图表。需保留 GPU 运行时存档，复算本身只用 CPU。复验命令不重新提交 GPU 作业。

```bash
set -e
source runtime.sh
cd "$E6/extension/site_intervention"
control="$E6/extension/operations/control.py"
"$PY" -B "$control" run site_assess.py check
for pair in 'smoke KSDD2' 'dev KSDD2' 'normal all' 'cal VisA' 'cal MVTec' 'cal KSDD2' 'test VisA' 'test MVTec' 'test KSDD2'
do
  read -r stage dataset <<< "$pair"
  "$PY" -B "$control" run site_process.py verify "$stage" "$dataset"
done
"$PY" -B "$control" run site_support.py --verify
for dataset in VisA MVTec KSDD2
do
  "$PY" -B "$control" run site_assess.py "$dataset" --workers 6 --verify
  PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B "$control" run site_assess.py "$dataset" --mode audit
  "$TP" -B ../gpu_reports/export_assess.py P17 "$dataset" --verify
done
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B "$control" run site_curves.py --verify
```
