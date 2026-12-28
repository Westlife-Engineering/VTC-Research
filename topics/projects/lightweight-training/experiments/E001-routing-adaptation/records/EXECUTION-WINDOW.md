# E001 · 2026-12-28 六小时执行与交接

**执行已暂停。** 用户指定的窗口为北京时间 15:38:17 至 21:38:17（UTC 07:38:17 至 13:38:17）。GPU41 最后一个实验于 21:18:31 退出，21:18:40 原占位全部恢复，21:18:49 核验 0–7 号卡均由原占位管理。其后只用 CPU 做分析、测试和记录核验。未设置自动恢复。研究结果见[实测报告](../REPORT.md)，后续问题见[探索树](../TREE.md)。

## 按实际进程计时

**local-measurement** · 8 张 RTX 3090。时间是每个 GPU 进程启动至退出的秒数，包含初始化、加载、训练或推理及进程内落盘。不计 CPU 分析、空闲间隔和占位，不可用于比较模型时延。成本按运行去重，一份权重被多个比较引用只计一次。

|用途|窗口中新启动|开始时已在运行|新增 GPU·h|跨起点计入 GPU·h|合计 GPU·h|
|---|---:|---:|---:|---:|---:|
|训练|92|8|19.16440|1.92667|21.09107|
|评测|581|0|21.20825|0|21.20825|
|准备|10|0|.27334|0|.27334|
|合计|683|8|40.64600|1.92667|42.57266|

- 691 个与窗口有交集的 GPU 进程均登记为 passed。起点时已有的 8 个 A7 训练只计算落在窗口内的时间，跨界部分按秒级 UTC 时间截取。合计由未舍入数据计算。分支和卡号两种汇总独立复核，见[各研究分支](../results/window_families.csv)和[各卡](../results/window_devices.csv)。
- 单次最长是 DScale5-camera-t320，1,279.38 秒，包含退出时间，低于 30 分钟。所有退出记录中 /home 可用空间最小值为 180.37 GiB，此值只反映退出时采样。未发现同卡运行交叠、漏登记或未退出的 GPU 实验。[全实验运行索引](../results/runs.jsonl)有 2,096 条历史记录，包含窗口外的工作，SHA-256 为 `86126e0b6e162c595be28ded88b5e82901833c11c4026fe370f81e6d447d228c`。
- 工作树 `/home/zengzx/VTC-Research-lt-e001`，分支 `gpu41/lightweight-training-e001`，基线 `67c791f3f5a24d0a0986d26682d841d947ef2040`。截至上述停机交接时，成果保留在工作树中，尚未提交、推送或跨机传输。权重、训练快照、逐题预测与日志保留在本机 `$LT_ROOT`，即 `/home/zengzx/vtc-runs/lightweight-training/E001-routing-adaptation`。未引入外部数据、未启用工业教师。复查组已用于开发分析，dev3b、封存、整类留出和外部评测未用于选步或复查。

## 复核方法与证据

[核算程序](../lt/window_account.py)和[测试](../tests/test_window_account.py)核对登记、GPU 标识与独占空闲检查、命令、配置、退出、磁盘、时间、收据摘要及全量索引的一致性。运行时仍须使用本次对应的那版索引和原始证据目录。核算固定收尾时点，后续新增运行须按本次索引快照或另行登记窗口。下列输出目录须不存在。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' taskset -c 28-29 timeout 400 "$LT_PY" -B -m lt.window_account --out "$LT_ROOT/scores/e001-window-$(cat /proc/sys/kernel/random/uuid)"
```

以下为原始证据与 SHA-256。首项为目录中 summary.json，内含 runs.csv、families.csv 与 devices.csv 的摘要。明细 runs.csv 留在执行端。占位交接以调度日志最后一次 reservation_restored 和只读检查 owned_check 交叉核对。

- `$LT_ROOT/scores/e001-window-20261228T131849Z-450f2c51-54ef-4f41-b829-37c04bd54e71`，`bbca82d4ee08162fb9fb1819bca3eb4d7f589778007713238ad492df7390e6e2`。
- `$LT_ROOT/logs/a13-midpoint.log`，`3ade894a445c59bd737ce84f3b2e97479b040f0e8e2ea445f9072ba02b3b09b6`，同名 rc 为 0。
- `$LT_ROOT/logs/user-stop-handover-20261228T131849Z.jsonl`，`1cebd8511ddd4f348016df04035f93a45000cbed6d12d50ded43f355b18713d9`。

## 实际训练曝光与有效更新

[逐训练进程](../results/window_training.csv) · [跨进程去重](../results/window_coverage.csv) · [按完整训练路径看端点和损失](SCALE-ENDPOINTS.md)。下列数字只统计窗口内新启动的 92 次训练。继承父状态的作业从实际分叉步算起。多个模型重复读同一图片只增加曝光次数。训练来源包括多种预热、专项与重复实验，集合并集不代表某个模型见过全部样本。

|计数对象|数量|定义|
|---|---:|---|
|待检工件 / 待检图片|7,872 / 14,016|以数据集中工件目录、图片路径去重|
|正常参考工件 / 参考图片|48 / 240|跨第一与第二参考去重，与待检工件不相交|
|待检图与参考图配对|16,320|有序图片对|
|路由视图 / 不同待检压缩输入 / 不同双图输入|22,848 / 21,696 / 23,232|双图加路由和预算，或按进入 Adapter 前的位置与特征摘要计。V6 还计额外特征|
|独立题号 / 实做问次|51,264 / 626,688|同图可能有改写和分解题。每个题号只对应一张待检图，独立题号并不保证独立标签|
|工件曝光 / 执行步数|208,896 / 26,112|每步 8 件，每件三问|
|至少一组有效 / 全部组有效|26,100 / 26,096|同一参数组内实际学习率与梯度范数都大于零|
|至少一组有效的步所含问次|626,400|含权重调整及代理梯度，不能当作等权独立监督数|
|送入语言模型的待检 / 参考视觉token|38,338,560 / 10,027,008|按每次单问前向计，非视觉塔运行次数|

**有效更新的边界。** 末步所有组学习率均为零的有 12 次，分布在 A8 两次、A12 四次、A14 四次和 V6 两次。另有四次 V6 末步只有一个投影继续更新。正常计入完整训练成本与曝光。16,896 步有参数位移范数记录，可逐步交叉核对是否为零。其余步数只核验学习率和梯度，不推断浮点权重必然改变。窗口开始前已启动的 8 个 A7 进程在表中另列 crossed=1，训练读数覆盖其完整生命周期，只有 within_s 截取窗口，不能把整条 A7 监督都并入新启动训练。

[执行核对程序](../lt/window_training.py)从锁定的运行表逐个验证 evidence.json 及配置、输入、计划流和更新记录摘要，将实际输入与按步截取的计划后缀对齐，沿用[训练指纹](SUPERVISION-LEDGER.md)的视觉输入定义。[五项测试](../tests/test_window_training.py)覆盖不同机位、换参考、不同路由产生相同特征、零率、部分更新与计划错位。首次核查把配置 ref_k 的单元素列表当成标量，触发拒绝，未出表。按原配置核验 [16] 后重跑。另用各计划流尾段和参数组最大学习率独立自查 92 个作业，工件、图片、题号、配对、路由和有效步数均吻合。

```bash
source ./env.sh
window="$LT_ROOT/scores/e001-window-20261228T131849Z-450f2c51-54ef-4f41-b829-37c04bd54e71"
out="$LT_ROOT/scores/e001-window-training-$(cat /proc/sys/kernel/random/uuid)"
CUDA_VISIBLE_DEVICES='' timeout 255 taskset -c 30-31 "$LT_PY" -B -m lt.window_training --window "$window" --out "$out"
cmp "$out/training.csv" results/window_training.csv
cmp "$out/coverage.csv" results/window_coverage.csv
```

- `$LT_ROOT/scores/e001-window-training-20261228T132654Z-2a9b303a-c324-4aa0-8836-c9e3ef0f5c45`，`5dd8f090aa61c2ec63f8de9cdc2d5d8da4aed3b62e0f135236deced7a816e3a1`。

## 交接时的证据检查

[评分摘要索引](../results/verified_summaries.csv)记录 66 份训练、复查和相关诊断摘要，以及每份摘要在 outputs 中直接列出且有 SHA-256 的同目录文件数。共核验 289 个此类文件，摘要和直接输出均吻合。范围限于相应记录里在同一行写明目录和摘要的条目，含本轮复用的历史证据。多层目录、其他写法和未列出摘要的文件不计入此数。没有把校验和相符当作重跑模型。可在 E001 目录以以下命令核对。

```bash
source ./env.sh
"$LT_PY" -B - <<'PY'
from pathlib import Path
import csv,hashlib,json,re
from lt.locks import ROOT,digest
f=Path("results/verified_summaries.csv")
assert digest(f)=="f5b50f12a92b639e4ae768951d3df17d7deb82d53c3d993e4ad4b7b9f45f41dc"
with f.open() as fin:
    sources=list(csv.DictReader(fin))
assert len({r['source'] for r in sources})==len(sources)
n=0
for row in sources:
    d=ROOT/"scores"/row["source"]
    p=d/"summary.json"
    assert digest(p)==row["summary_sha256"]
    outputs=json.loads(p.read_bytes()).get("outputs",{})
    count=0
    for k,h in (outputs.items() if isinstance(outputs,dict) else ()):
        if (d/k).parent==d and isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h):
            assert digest(d/k)==h
            count+=1
    assert count==int(row["flat_outputs"])
    n+=count
print(len(sources),n)
PY
```

**保存位置。** 交接目录 `$LT_ROOT/provenance/stop-20261228T133817Z/` 按用户指定的窗口终点命名。保存基线、分支、原环境 pip.freeze（SHA-256 `eeaba959fe56e30c4abdb4bbd8db245087e20cda47df45c6392eeecf75f16f14`）、工作树状态、受跟踪文件差异，以及本专题代码、配置、记录和汇总文件的本机副本。各 GPU 批次另有运行时的源码、配置与证据，不依赖交接副本复原当时执行的版本。交接目录只留在 GPU41。

## 收尾检查

- **占位。** 北京时间 21:36:14 只读复查调度器、守护进程、运行锁和各卡进程归属。0–7 号卡全部由原占位持有，未发现仍在使用 GPU 的本次实验。证据 `$LT_ROOT/logs/user-stop-final-20261228T133614Z.jsonl`，SHA-256 `f3f25437aad28654846801c58b2ade28c4f844ff815b82697694dbfa16cf738b`。
- **运行索引。** 2,096 条历史索引与单独的登记记录按 Run ID 一一匹配，含 2,074 条通过、18 条未完成和 4 条失败。保留窗口开始前的失败与不完整尝试。窗口内交叠的 691 个 GPU 进程均通过。另检查 472 份 CSV 的列数和表头、13 份 SVG 的 XML、代码与测试共 757 份 Python 源文件的语法。
- **自动测试。** 下列命令发现 1,780 项，1,684 项通过，96 项依赖特定历史工件、缓存或单独启用的重放检查，本次标记跳过。无失败和报错。日志 `$LT_ROOT/logs/all-tests-56.log`，SHA-256 `f1bed8021eaa92b68ee53cffb12991674be528bf002289c85a3957fcdb262ff9`。仓库索引重建、仓库校验与 git diff --check 通过。仓库检查不代替实验质量复核，另见[训练证据](TRAINING-EVIDENCE-REVIEW.md)、[扩量](SCALE-RELEASE-REVIEW.md)和[梯度](GRADIENT-RECHECK-REVIEW.md)的独立核算。

```bash
source ./env.sh
CUDA_VISIBLE_DEVICES='' "$LT_PY" -B -m unittest discover -s tests -v
```
