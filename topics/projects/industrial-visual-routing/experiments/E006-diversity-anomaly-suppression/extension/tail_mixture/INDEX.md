# P39 完整位置索引、原分复核与配对重抽

索引读取 [P39 扫描回执](tm_run.py)，保留 `spare_iso_omit` 的全部位置。三库共用同一套坐标，依次为 3,465 个风险、15 个 CP31 阈值、8 个动作和各风险的真实变点。空扫描片的起止偏移相等。每个产品按校准和测试原分向量的 FP64 位模式建立码本。对于同库同分的完整位置，`owners` 保存首次出现的位置，`slots` 保存每个原位置对应的同分组。

逐产品复核重算原分读数、校准切点和适用的单删余量。计数逐项相等，连续读数沿用 P33 原容差。配对重抽沿用 P33 的样本分组和随机流，每次重抽重新计算产品校准阈值。输出包含 24 个逐对照的胜出次数、21 个对照与 AP192 的汇总比较，以及 2,000 次重抽的联合胜出位掩码。原始观测单独用于核对通过条件。

## gpu41 入口

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
mixture_dir="$E6/extension/tail_mixture"
"$PY" -B -u "$mixture_dir/tm_index.py" seal
for dataset in VisA MVTec KSDD2; do
    "$PY" -B -u "$mixture_dir/tm_index.py" "$dataset"
    "$PY" -B -u "$mixture_dir/tm_points.py" "$dataset" --workers 3
    "$PY" -B -u "$mixture_dir/tm_replay.py" paired "$dataset" --workers 4
    "$PY" -B -u "$mixture_dir/tm_replay.py" joint "$dataset" --workers 4
done
```

以上各入口加 `--verify` 可逐文件重算已有回执。索引、抽样和联合比较的运行标签依次为 `mixture-index-<dataset>`、`mixture-bootstrap-<dataset>` 和 `mixture-joint-<dataset>`。逐产品复核回执位于 `$R/extension/tail_mixture/points/<dataset>/accepted.json`。

## 读取接口

- [`tm_index.read_index(dataset, fields)`](tm_index.py) 返回回执及所请求的 NPY 数组。用 `offsets` 定位每个原扫描片，用 `owners` 和 `slots` 连接库内同分组与完整位置。省略 `fields` 会读取全部索引数组。
- [`tm_replay.joint.read(dataset, requested)`](tm_replay.py) 返回回执及库内去重后的 `counts`、`against` 或 `mask`。默认读取前两项。用 `result[name][slots]` 回映到全部完整位置。每个 `mask` 有 250 个字节，按大端位序打包 2,000 个重抽结果。
- [`tm_points.check(dataset)`](tm_points.py) 返回复核回执及各产品的只读评分表。产品顺序与索引回执的 `categories` 一致。

## 开发核验

```bash
"$PY" -B -u "$mixture_dir/test_tm_index.py"
"$PY" -B -u "$mixture_dir/test_tm_index.py" --prior
```

三项合成测试通过，覆盖不等宽切点与空片、回执重算和重开、FP64 邻值与有符号零、同分回映及所有点的单删校验。真实档位小试从 P39 的 `TM0006` 顶点重算 CP31 阈值 0.435696935861624 处的 13 个相隔位置。VisA、MVTec、KSDD2 的原读数和适用单删余量最大误差分别为 2.22e-16、3.33e-16、2.22e-16。三库的 2,000 次配对汇总、24 项逐对照计数与联合胜出掩码均逐值匹配已签收 P37。小试证据位于 `$R/tmp/tm-index-check/prior.log`。
