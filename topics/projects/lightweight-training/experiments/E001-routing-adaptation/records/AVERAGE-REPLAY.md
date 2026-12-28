# DScale5e · 末三次快照等权平均的复算和复查

2026-12-28 11:31 UTC · gpu41 · Tier 3 · CPU 准备验收。已按[冻结方案](LATE-AVERAGE.md)生成[六项配置](../configs/average-recheck.json)，[推理入口](../lt/average_probe.py)与[评分器](../lt/late_average.py)通过合成自查。此时新增 GPU 复查为 `not-run`，真实评分为 `unverified`，尚无质量结论。CPU 核验没有读取真实预测。

## 来源与加载

- 冻结原件位于 `$LT_ROOT/scores/dscale5e-prereg/LATE-AVERAGE.md`，与工作树文件的 SHA-256 同为 `a47c3b6f8128ee07f62f425ff2eaf4d6a9e195db20893b52e3f97182947d5e71`。正式配置 SHA-256 为 `100143a9eff08cc2f06235ac52073976f50fb7f3cd95665cbe2272f668d9055e`。宿主和数据版本、路由与题面分别见 [PLAN](../PLAN.md)、[DScale5](LARGE-EVAL.md) 和 [A6](SELECTION-DATA.md)。
- 从[原选择](LARGE-RESULTS.md)收据读候选与部署对照。配置 `common` 指明 DScale5 和 DScale3 原收据路径与摘要。核对同一网络第 672 步父模型、分支、训练段、流、曝光量和 18 个候选的文件与模型摘要。每个作业只有一个训练父运行，三份文件均在该目录。配置的 `init` 和 `init_sha256` 锁定 **最后一份输入文件**。三份来源完整列在 `average_sources`，部署模型以 `average_weights` 为准。每次从原文件重新构造，不额外保存模型副本。
- `average_probe` 复用原 B3 前向的私有模块实例，只替换准入、模型初始化及版本标记。单件三问同批，首参考 16 个视觉token，待检图 64 个视觉token，固定 Global、DIV、Pool 顺序。缓存缺失即停。每项应完成 576 件、1,728 问，视觉缓存命中 1,152 次、写入 0 次。派发预留 8 GiB，另保留通用磁盘下限。训练、选步、部署时延都不在新作业内。

## 参数距离核验

**local-measurement** · 冻结比较后的附加诊断，不用于选择权重。将每个 Adapter 的全体浮点张量拼接，以 FP64 计算欧氏距离。平均权重已转回原 FP32，再与原始单点比较。另用 NumPy FP64 对每个张量复算并按原 dtype 核对相等。MLP-512 共 3,674,112 个参数，Transformer-320 共 3,694,720 个。六个平均状态与各自第 1,056 步单点距离最小，但都与其有别。距离不度量任务能力。

|网络|后缀|平均至 960|平均至 1,056|平均至 1,152|1,152 至 960|
|---|---|---:|---:|---:|---:|
|MLP-512|replay|1.2784|0.8359|1.3458|2.4884|
|MLP-512|camera|1.4667|0.9561|1.5633|2.8768|
|MLP-512|newnormal|1.2895|0.8252|1.3379|2.4950|
|Transformer-320|replay|1.4722|0.8904|1.5152|2.8520|
|Transformer-320|camera|1.3754|0.9040|1.6060|2.8504|
|Transformer-320|newnormal|1.3427|0.8137|1.2957|2.5103|

基线 `67c791f3f5a24d0a0986d26682d841d947ef2040` 加工作树。CPU 20–23，证据在 `$LT_ROOT/scores/dscale5e-cpu-20261228T113112Z-gpu41-aed28d0b-252d-46c7-b409-8d321f9c083d`。[合成测试](../tests/test_late_average.py)涵盖 FP64 运算、来源及摘要错配、跨分支拒绝、清单与模拟 B3、产品配对、旧收据漂移和评分命令。初测构造错误摘要的用例混用了列表和元组，修正用例后六项重跑通过。此次为实现者自查。

|文件|SHA-256|
|---|---|
|sha256.txt|`ab99dfc4c07783c91e505ec941d0b9cf5cf3acaf44049b2d4d6b4414a2bf9e7b`|
|tests.log|`397d97a85be07a7839553a15ff86921018c0100781f31ad3baeb2fd52bdbbda5`|
|weights.log|`963b0d44e4dc66687b595b61168ce5a69dca264731713ec67574e8fe65840a08`|
|geometry.csv|`7ea942e66d43546a5708740f7281b379b6dbff654251c5bd9a7303cfa5a00170`|

## 运行与读表

实验目录下执行。正式配置已导出，命令保留用于追溯，遇同名文件会拒写。下方 CPU 核验可另建临时目录重跑。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# taskset -c 20-23 timeout 1450 "$LT_PY" -B -m lt.late_average --write-configs
export TMPDIR="$(mktemp -d "$LT_ROOT/tmp/dscale5e-XXXXXXXX")"
D="$LT_ROOT/scores/dscale5e-cpu-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$D"
echo "$D"
sha256sum records/LATE-AVERAGE.md configs/average-recheck.json lt/average_probe.py lt/late_average.py lt/worker.py tests/test_late_average.py > "$D/sha256.txt"
taskset -c 20-23 timeout 1450 "$LT_PY" -B -m unittest discover -s tests -p 'test_late_average.py' -v 2>&1 | tee "$D/tests.log"
taskset -c 20-23 timeout 1450 "$LT_PY" -B - "$D" <<'PY' | tee "$D/weights.log"
import sys, torch
from pathlib import Path
from lt import late_average as a
torch.use_deterministic_algorithms(True)
d = Path(sys.argv[1])
a.ap.ts.rt.check_training_code(a.EXP)
spec, points = a.ap.grid()
assert len(points) == 32 and a.identical(a.read(a.EXP/a.SPEC), spec)
rows = []
for j in spec["jobs"]:
    c = dict(**a.ap.HOST, **spec["common"], **j, soft_limit=1580,
             source_hash="test", source_dir="test", commit="test")
    a.ap.validate(c, spec)
    rows.append(a.geometry(j))
    print(j["label"], j["average_weights"])
a.fc.save(d, "geometry", rows)
print(a.digest(d/"geometry.csv"), a.digest(a.EXP/a.SPEC))
PY
sha256sum "$D"/*
```

统一调度器将 `configs/average-recheck.json` 作为 `DScale5e.recheck` 派发。以下命令为 `unverified`，仅在六项新作业完成登记且 [DScale5 原复查](LARGE-CHOICE.md)验收后使用。`D5_CHECK` 为该复查目录绝对路径，`SHA` 为已验收的 `summary.json` SHA-256。

```bash
source ./env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NEW_PATH="$LT_ROOT/scores/dscale5e-recheck-$(date -u +%Y%m%dT%H%M%SZ)-gpu41-$(cat /proc/sys/kernel/random/uuid)"
taskset -c 20-23 timeout 1450 "$LT_PY" -B -m lt.late_average \
    --out "$NEW_PATH" --recheck "$D5_CHECK" --recheck-sha "$SHA"
```

1. 核对原复查收据和训练链，先逐字节复算原来源、成本、指标和配对表，再用相同的题面、位置、布局及压缩输入摘要核对新增六项。原第 672 步用于回核，退出最终比较。六条轨迹各自按第 1,152 步、原独立选步和第 1,056 步配对。两条 replay 的原选择均为末步，故共 16 个不同的复用端点。加六个平均权重共 22 行。
2. `sources.csv` 的 `reused` 区分复用和新增，`last_source_sha256` 指最后一份输入，`weights` 指实际评估模型。`summary.json` 分列新增与复用的 GPU·h，记录配置、原始复查和输出摘要。`metrics.csv` 按 `method=average` 或 `single` 区分模型，平均行的 `step` 代表所需训练终点。`geometry.csv` 应与上表源文件一致。
3. 在 `comparisons.csv` 中先查 `contrast=average_minus_1152, metric=ce, subset=all` 的六行。负值代表候选交叉熵下降。`average_minus_chosen` 和 `average_minus_1056` 为辅助比较，`before_step` 给出真实对照步数。`singles` 是可见件三问全对，`vis_alarm` 分可见召回、正常误报、不可见误报。二值指标的 `up/down` 指指标从 0 到 1 及从 1 到 0 的件数，`corrected/regressed` 指同件严格改对及改错。无效首符号既不报警也不算答对，故负例的改对数未必等于报警下降数。`lo/hi` 为原产品配对重抽区间。
