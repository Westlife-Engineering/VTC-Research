# P16 对 P8 D1 十近邻差异的 CPU 复核

Tier 3，gpu41 CPU。复核范围为 [P8 差异检查](../scales/d1_check/FINDINGS.md) 的全部 17 张选集差异图和 17 张配对图。按冻结库序从同产品同集图中选择距离最近且尚未使用的对照，距离并列取较小库序。完整队列通过 `en_audit.read_join('full')` 读取 876 张签收图。正式结果按 `key` 连接签收、矩阵和逐步选择证据。

## 数值路径与来源

- **归档 P1** 提供原 GPU 192 步选序、入模集合及 A⁰。每行按 P8 签收的 `row_sha256` 和 P16 签收表的 `p1` 指针定位，关联原图、冻结输入签名、同产品库、整图留出成员和首模板。
- **P16 GPU 重跑** 的输入是签收原始行 `evidence.d1` 中真实 FP32 原始 Gram、残差距离及前 20 近邻。复核检验矩阵哈希、近邻行序、距离与共享 A⁰，然后用原 C++ 选择器重建 192 步轨迹。每张要求该选序与 P1 签收相同，且秩映射回退步数与 P16 记录相同。全量签收引用的两张 pilot 图仍定位至原 pilot 回执。
- **P8 CPU** 对 34 张逐图读取冻存 BF16 merger，核对张量哈希和对应图的视觉、输入及位置哈希。沿用 CPU FP32 归一化、整图留出、完整点积、FP32 余弦距离、稳定排序、P8 C++ 顺序前缀均值、Torch 残差与原 C++ 秩映射。用历史共享 A⁰ 重建 P8 选序哈希、首异步、更替数、回退数及 A⁰ 误差。全量其余行的同序性由签收 CPU 选序哈希核对。同集性与更替数使用 P8 相对 P1 的签收值，其前提为 P1 与 P16 的实际重建选序逐图一致。
- **交叉复算** 对每张详细样本组合 2 种原始 Gram（CPU、GPU）、3 种残差距离（CPU、GPU、固定 P16 实测十近邻后沿 P8 CPU 路径重建）和 2 种 A⁰（共享 GPU、CPU 最近距离）。各组合保留选择顺序、集合更替、相对两个端点的首异步，以及两个原始端点首异步共同前缀下的两格优先分。若某组合自身前缀与共同前缀相同，其获胜格和分值还须逐值匹配 C++ 选择器。

GPU 残差原始证据字段是 `residual_10` 距离。残差距离误差直接比较该字段，补充的 Gram 误差按两端各自用 FP32 算 `1 − distance` 后比较。近邻 rank、选择步从 1 起算，查询格、余库行、原库序和矩阵行列从 0 起算。邻居证据记录按查询格优先、近邻 rank 次之定位的首处变化，以及两个首异选格的第十和第十一近邻。CPU 同一 GPU 行的距离从 P8 完整点积矩阵读取。CPU 候选在 GPU 前 20 以外时，GPU 同一行的 rank 与距离留空。

## 运行与产物

从 gpu41 上 `~/VTC-Research-routing-E006` 的 E006 实验目录执行。待 P16 全量签收后运行 `run`。将命令参数改为 `verify` 并另选 tmux 会话名和日志名，可逐表重新计算并校验 SHA-256。

```bash
cd ~/VTC-Research-routing-E006/topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression
tmux new-session -d -s e006-d1-replay-full 'source ./runtime.sh; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; cd "$E6/extension"; log="$R/extension/expanded_normal/rebuild-d1-full-01"; if "$PY" -B operations/control.py run expanded_normal/d1_replay.py run > "$log.log" 2>&1; then printf "0\n" > "$log.rc"; else printf "%s\n" "$?" > "$log.rc"; fi'
```

`expanded_normal/results/d1/` 的 CSV 均限制在 5 MB 以下。原始回执路径以 `$R` 为根。矩阵和完整稳定检索保留于原始回执或按公开命令重算。

| 表 | 内容 |
| --- | --- |
| `cohort.csv`、`summary.csv` | 逐图的 P8/P1/P16 选序哈希、P1/P16 集合哈希、同序与同集、签收路径，以及全量、数据集与产品计数 |
| `pairs.csv` | 17 个 P8 差异图与原对照图键 |
| `replay.csv` | 34 图选序、更替格、矩阵哈希、最大误差坐标及首异步选格，含固定近邻的残差比较 |
| `swaps.csv` | 每图 12 个交叉复算组合，含各自选序及共同前缀下两端候选的秩、距离、映射后多样性、A⁰ 和优先分 |
| `neighbors.csv` | 前 10 及前 20 的身份首异和首异选格两侧，含余库行、原图 ID、原库序、源格、距离及同身份跨端距离 |
| `sources.csv`、`runtime.csv` | 签收文件及 SHA-256、实现与原生库哈希、运行环境 |

## 已检查的范围

2026-12-18 北京时间，6 项合成回归测试通过。真实小试经 `operations/control.py run expanded_normal/d1_replay.py check-pilot` 复核了两张 MVTec toothbrush 图。两张均匹配签收的 P8 CPU 和 P1 选序及集合，前十近邻集合差异均为零格。小试日志为 `$R/extension/expanded_normal/rebuild-d1-pilot-02.log`，退出码为 0。正式的 34 图矩阵诊断、876 图统计和结果文件复验待执行。

```bash
source ./runtime.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m unittest discover -s "$E6/extension/expanded_normal" -p test_d1_replay.py -v
```
