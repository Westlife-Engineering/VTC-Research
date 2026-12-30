# E002 增量实验复核手册

[主计划](PLAN.md) · [预登记与取舍](INCREMENT.md) · [原始口径](RUNBOOK.md) · [最后一组及最终释放](RUNBOOK-RESUME.md)

本次只在 gpu41 的 `~/VTC-Research-lt-e002` 下工作。进入 `topics/projects/lightweight-training/experiments/E002-model-guided-routing` 后再设置路径。P 和首轮数据源只读，不把环境变量 E002_RUN 设到两者。R、X、Y、W 各有自己的 `config`、`provenance`、`work`、`logs` 和 `summary`。X、Y、W 的 `dataset` 存工件及扩展锁，`cache` 下按支持分开。

```bash
BASE="$HOME/vtc-runs/lightweight-training/E002-model-guided-routing"
P="$BASE/20261229-gpu41-deep"
R="$BASE/20261229T054014Z-gpu41-6d7a3d3576cb4642bec5374f509222da"
X="$BASE/20261229T061109Z-gpu41-df226ce91cc8434aae8dc2eb01494eae"
Y="$BASE/20261229T080003Z-gpu41-df611e4e39c047b59cc07d4c9ab15267"
W="$BASE/20261229T105917Z-gpu41-0c2099824194466882277b30f5705dc6"
export E002_RUN="$R" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source env.sh
sha256sum PLAN.md "$P/data/MANIFEST.sha256" {"$X","$Y","$W"}/dataset/data/MANIFEST.sha256
```

## 如何找到一条生成

1. 在对应运行的 `summary/<表>/cases.csv` 按 arm 和 pair_id 找到工件、读数和题型。用相应的 `dataset/data/pairs.jsonl` 按 pair_id 查 normal、visible 和 support。R 直接读 P 的 `data/pairs.jsonl`。按 view_id 与题型构造 `<view_id>::<kind>`，在 `data/questions.jsonl` 核对标签、菜单和题目。菜单循环换序保留原 ID，实际正文另验摘要。
2. 评分器的 `audit.json` 或汇总 JSON 中的 files、shards 记录原文件位置和 SHA-256。每个工作进程的目录是 `work/<阶段>/<分片>`，有单独的 `pairs.json`、`answers/*.jsonl`、`logs/<尝试>.json` 和同名日志。元数据列出 argv、UUID、PID、采样峰值、时间及退出状态。`logs/timing.jsonl` 是进程内计数。复用行须核对原键、选择指纹与实际回答。对照重放或影子分数不计独立工件。
3. 用 `config/<阶段>.queue.json` 确认当时的命令、样本以及 `provenance/<阶段>/source.json`，后者同时校验相邻的 `source.tar.gz` 与其中各文件。源码沿途有增补，报告中的重算使用各次对应版本。每次的 Git 差异、状态与运行环境另见快照旁文件和 `provenance/pip.freeze`。X、Y、W 的锁定候选、批次、原图和缓存逐级记录在 `config/preregistered.json`、`dataset/expansion.json`、`acceptance/expansion.json`、`acceptance/inputs.json` 和 `acceptance/cache-R*.json`。
4. `logs/gpu-dispatch.jsonl` 记录逐卡交接。每次释放后独立核对进程的所有者、父子关系、UUID、锁和至少 12,000 MiB 占用，明细为 `logs/holds-<tag>.json`。末尾用 `e002.inc_account` 逐项验算归还与重叠。运行时 GPU·h 按每个 GPU 工作进程从启动到退出之和计，包括加载、失败和内部等待。卡外空档按相交时间段合并后计，不能累加并发阶段的墙钟。占位没有计入工作进程用时。
5. 旧队列包含绝对路径。重算用独立输出目录，勿重投历史队列。同一工件池内的各实验沿用已锁定的工件和支持，P、X、Y、W 之间查询工件组互斥，旧候选的阈值与新候选的阈值分别由相同折内的正常件计算。所有改阈值、投票、镜像分数合并与分流均另表列示，原始生成文本保留。

## CPU 校验示例

下式读取完整已验收分片。临时目录只存重算结果，不改原始文件。CPU 回放引用各阶段快照中的哈希，新增算法的后续文件不会替代该阶段版本。

```bash
CHECK=$(mktemp -d)
"$E002_PY" -B -m e002.inc_weight_audit --source "$R/summary/context/audit.json" --out "$CHECK/weight"
cmp "$R/summary/weight/main.csv" "$CHECK/weight/main.csv"
"$E002_PY" -B -m e002.inc_menu --source "$X/dataset" --cases "$X/summary/x3/cases.csv" --direct "$X/summary/direct/cases.csv" --out "$CHECK/menu"
cmp "$X/summary/menu/main.csv" "$CHECK/menu/main.csv"
"$E002_PY" -B -m e002.inc_vote --source "$P" --mirror "$R/summary/mirror.json" --parent-index "$R/provenance/parent-cache.json" --out "$CHECK/vote"
cmp "$R/summary/vote/main.csv" "$CHECK/vote/main.csv"
```

## 复核换机、分题与评价重抽

再设 `Y="$BASE/20261229T080003Z-gpu41-df611e4e39c047b59cc07d4c9ab15267"`。三次运行有独立目录，P、X、Y 数据各180、360、720对。Y 的首四份失败锁、对应的近重原始比较在 `$Y/dataset-failed-0{1,2,3,4}/.expand-staging/data/qc.json`。旧分组与隔离依据见 `dataset/expansion.json`，最终核对位于 `acceptance/expansion.json` 及 `acceptance/inputs.json`。X 的旧 manifest 中 run_id 取嵌套文件夹名 dataset，验收按绝对路径与真实 MANIFEST 哈希，Y 在生成时已带正确 Run ID。不可仅按 expand_1 等批次名跨 Run 拼接。

下面的 CPU 复核使用正式运行的既有表作为输入，所有输出都写到新目录。匹配 arm、pair_id、support、question_id。审计记录包含输出路径或时间时，比较数值表。原始分差、原始答对、外层决策分别留档。

```bash
export E002_RUN="$X"
CHECK=$(mktemp -d)
"$E002_PY" -B -m e002.inc_camera_stats --study J7 \
  --cases "$X/summary/camera-qwen/cases.csv" "$X/summary/camera-ad/cases.csv" \
  --config "$X/config" --out "$CHECK/camera"
cmp "$X/summary/camera-policy/factor.csv" "$CHECK/camera/factor.csv"
"$E002_PY" -B -m e002.inc_camera_detail --root "$X/summary" --out "$CHECK/strata"
cmp "$X/summary/camera-detail/main.csv" "$CHECK/strata/main.csv"
"$E002_PY" -B -m e002.inc_bank_allocation --folder "$X/summary/few-joined" --out "$CHECK/allocation"
cmp "$X/summary/bank-allocation/main.csv" "$CHECK/allocation/main.csv"
"$E002_PY" -B -m e002.inc_readout_audit --root "$X" --out "$CHECK/split"
cmp "$X/summary/readout-audit/split.csv" "$CHECK/split/split.csv"
```

`short/main.csv`、`ablate/main.csv` 等的 hit10 是合并批次后留品，按批决策应读对应 `paired*.csv` 的 `batch_hit10`，也可在逐件层按批重新拟合。个别专用 worker 如 `inc_few_readers_check` 已在导出时把分批列移到 hit10，并将合并门命名为 merged_hit10，优先看每表的 audit 与生成脚本。对照差用 `contrast` 列，单臂 `value` 以本行 n 为分母。正常图没有缺陷类型和位置真类，若诊断列在正常上计算强制第一，使用同对异常的标签作负控；正常实答唯一的正解始终是无缺陷。

## 查找实际运行命令

四份运行的 `config/*.queue.json` 是 GPU 调度命令的原件。每份有当时允许卡、样本清单、工作目录及源码包指纹。下式仅列出校验后的历史单卡命令，不改动现场。环境入口还是本目录 `env.sh`，普通进程 B1，调度器在进程外指定物理卡。每次交接前，调度器再次检查占位 PID、启动时间、UID、父进程、UUID、其他任务、磁盘与截止。实际派发命令为设置当次 E002_RUN 后执行 `"$E002_PY" -B -u -m e002.inc_dispatch <阶段>`，分片中 E002_RUN 改到 work 下的新私有目录。

```bash
"$E002_PY" -B - "$R" "$X" "$Y" "$W" <<'PY'
import json, shlex, sys
from pathlib import Path
from e002.config import digest
for root in map(Path,sys.argv[1:]):
    for f in sorted((root/"config").glob("*.queue.json")):
        z = json.loads(f.read_bytes())
        stage = z["stage"]
        s = root/"provenance"/stage/"source.json"
        assert digest(s)==z["source_hash"] and z["run"]==str(root)
        assert digest(s.with_name("source.tar.gz"))==json.loads(s.read_bytes())["tar_sha256"]
        for j in z["jobs"]:
            d = root/"work"/stage/j["name"]
            assert d.resolve()==Path(j["run"]) and digest(d/"pairs.json")==j["pairs_sha256"]
            print(root.name,stage,j["name"],shlex.join([sys.executable,"-B","-u","-m",*j["cmd"]]))
PY
```

## 复核类型菜单、查库与子块数值

相同验收程序写出的位置有约束。以下命令为**从已有验收表另算汇总**，写入新临时目录。用于实际验收的原始参数见后面的命令记录。J8 直接核同产品机位四对的共用菜单。两图的同类别分差来自真实生成保留的九项候选，先去无缺陷项，再对八个具体项重新归一。AD 现实答题会输出无效文本，不把它改成强制第一。

```bash
export E002_RUN="$X"
CHECK=$(mktemp -d)
"$E002_PY" -B -m e002.inc_label_stats --root "$X" --out "$CHECK/labels"
cmp "$X/summary/label-stats/factor.csv" "$CHECK/labels/factor.csv"
"$E002_PY" -B -m e002.inc_bank_policy --root "$X" --out "$CHECK/bank"
cmp "$X/summary/bank-policy/factor.csv" "$CHECK/bank/factor.csv"
export E002_RUN="$R"
"$E002_PY" -B -m e002.inc_inventory --out "$CHECK/weights"
cmp "$R/summary/checkpoint/parameters.csv" "$CHECK/weights/parameters.csv"
```

M6 的 CPU 初验未能逐位还原 GPU 归约。在原 GPU 重放 `ampreplay01` 时只采集输入张量校验量，不重新解码。每个 view 的 `evidence/inputs.json` 核对 `amplify01` 原始工件文件和每个 tensor 的 SHA-256，进程末记录汇总文件的哈希。CPU 验收命令另加 `--replay ampreplay01`。先比对 GPU 复算和所有保存张量，再核 CPU 的差异仅在相邻 BF16 数及其 FP64 中点，见 `R/summary/amplify/replay.csv`。没有将此数值例外套用给其他实验。

## 类别证据与排序

以下为已经执行的**原始命令记录**，保留首次输出路径。各程序拒绝覆盖。需复核已有工件时，下方另列可重跑的只读校验。所有路径变量按本页开头设置，工作进程的入口是各次独立队列中的 cmd。GPU41 的进程先进入对应分片目录环境，每个分片恰有一个 E002_RUN。

```text
export E002_RUN="$R"
"$E002_PY" -B -m e002.inc_amplify_check --root "$R" --wave amplify01 --replay ampreplay01 --out "$R/summary/amplify"
"$E002_PY" -B -m e002.inc_stats --cases "$R/summary/amplify/cases.csv" --refs target late24.avg64 --out "$R/summary/amplify/ci.csv"
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_label_grid_check --source "$X/dataset" --runs "$X"/work/labels01/types* --out "$X/summary/label-grid"
"$E002_PY" -B -m e002.inc_label_stats --root "$X" --out "$X/summary/label-stats"
"$E002_PY" -B -m e002.inc_bank_source_check --root "$X" --stage bsource01 --out "$X/summary/bank-source"
"$E002_PY" -B -m e002.inc_bank_policy --root "$X" --out "$X/summary/bank-policy"
"$E002_PY" -B -m e002.inc_word_check --source "$X/dataset" --runs "$X"/work/words01/words* --out "$X/summary/word-read"
"$E002_PY" -B -m e002.inc_h3_stats --root "$X" --out "$X/summary/word-stats"
"$E002_PY" -B -m e002.inc_semtrace_check --source "$X/dataset" --runs "$X"/work/semtrace01/trace* --out "$X/summary/semtrace"
"$E002_PY" -B -m e002.inc_semantic_geometry --root "$X" --out "$X/summary/semantic-geometry"
"$E002_PY" -B -m e002.inc_strength --root "$X" --out "$X/summary/strength"
"$E002_PY" -B -m e002.inc_ordinal --root "$X" --out "$X/summary/ordinal"
"$E002_PY" -B -m e002.inc_zoom_design --root "$X" --out "$X/summary/zoom-design"
"$E002_PY" -B -m e002.inc_partition
"$E002_PY" -B -m e002.inc_lens --root "$X" --checkpoint "$R/summary/checkpoint" --out "$X/summary/lens"
```

K1 首步预填充基于 J8 的全部 SS 问题。K2 使用原来的 355 条同品边和 5,434 个不同品类对照。K4 固定每个同机位的四个标签槽位，置换图像。K5 另核对两个检查点字母头和最终归一化的字节，使用 K1 的预测位。各验收表包含实际答案行号或指向相应的输入清单。原始工件、预测及向量都留在服务器。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_lens --root "$X" --checkpoint "$R/summary/checkpoint" --out "$X/summary/lens" --verify
CHECK=$(mktemp -d)
"$E002_PY" -B -m e002.inc_ordinal --root "$X" --out "$CHECK/ranks"
cmp "$X/summary/ordinal/main.csv" "$CHECK/ranks/main.csv"
"$E002_PY" -B -m e002.inc_h3_stats --root "$X" --out "$CHECK/words"
cmp "$X/summary/word-stats/ci.csv" "$CHECK/words/ci.csv"
```

## X 的分组、放大与读序，Y 的四批复验

本节后标为原命令的块列出当时入口和参数，**不要在已有输出目录执行**。复核时用下文的新输出示例，或在独立复现目录按生成顺序执行。缓存复用和门来源要用当时的清单检查。原来采用 CPU 单线程环境，多个进程可同时工作。此处省略已经在开头设置的环境变量。

X 原命令，按相应 worker 波次结束后分别执行。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_group_check --source "$X/dataset" --runs "$X"/work/group01/group* --out "$X/summary/group-read"
"$E002_PY" -B -m e002.inc_group_stats --root "$X" --out "$X/summary/group-stats"
"$E002_PY" -B -m e002.inc_zoom_check --source "$X/dataset" --runs "$X"/work/zoom01/zoom* --out "$X/summary/zoom-read"
"$E002_PY" -B -m e002.inc_zoom_stats --root "$X" --out "$X/summary/zoom-stats"
"$E002_PY" -B -m e002.inc_prefix_order_check --source "$X/dataset" --runs "$X/work/prefixorder01"/* --out "$X/summary/prefix-order"
"$E002_PY" -B -m e002.inc_prefix_order_stats --root "$X" --out "$X/summary/prefix-order-stats"
```

Y 原命令。先有 core01、control01、mid01 三次原始生成。分批计数须显式传入四份清单。选择仅依赖视觉塔的直接分数与带原生模型的分数分别核算。

```bash
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_check_pixels --source "$Y/dataset" --cache "$Y/cache" --support R1
"$E002_PY" -B -m e002.inc_direct --source "$Y/dataset" --cache "$Y/cache" --cohort "$Y/config/all.json" --support R1 --models qwen --tag direct
"$E002_PY" -B -m e002.inc_search direct --source "$Y/dataset" --cache "$Y/cache" --cohort "$Y/config/all.json" --support R1 --out "$Y/summary/g7direct1"
"$E002_PY" -B -m e002.inc_check_pixels --source "$Y/dataset" --cache "$Y/cache" --support R2
"$E002_PY" -B -m e002.inc_direct --source "$Y/dataset" --cache "$Y/cache" --cohort "$Y/config/all.json" --support R2 --models qwen --tag direct2
"$E002_PY" -B -m e002.inc_search direct --source "$Y/dataset" --cache "$Y/cache" --cohort "$Y/config/all.json" --support R2 --out "$Y/summary/g7direct2"
"$E002_PY" -B -m e002.inc_score --source "$Y/dataset" --cohort "$Y/config/all.json" --tag short --waves core01 control01 mid01 --no-parent --refs q16.pool core12.pool core12.avg64 late24.pool late24.avg64 q16.full late24.avg144 q16.pool.r2 core12.pool.r2 core12.avg64.r2 late24.pool.r2 late24.avg64.r2 q16.full.r2 late24.avg144.r2
"$E002_PY" -B -m e002.inc_stats --cases "$Y/summary/short/cases.csv" --out "$Y/summary/short/paired1.csv" --arms late24.pool q16.pool k24.avg64 late24.avg64 q16.full core12.pool core12.avg64 late4.pool randhalf.avg64 disperse.avg64 q24.pool div.pool full.full late24.avg144 --refs q16.pool core12.pool core12.avg64 late24.pool late24.avg64 q16.full late24.avg144 --split-ids "$Y/config/expand_1.json" "$Y/config/expand_2.json" "$Y/config/expand_3.json" "$Y/config/expand_4.json"
"$E002_PY" -B -m e002.inc_stats --cases "$Y/summary/short/cases.csv" --out "$Y/summary/short/paired2.csv" --arms late24.pool.r2 q16.pool.r2 k24.avg64.r2 late24.avg64.r2 q16.full.r2 core12.pool.r2 core12.avg64.r2 late4.pool.r2 randhalf.avg64.r2 disperse.avg64.r2 q24.pool.r2 div.pool.r2 full.full.r2 late24.avg144.r2 --refs q16.pool.r2 core12.pool.r2 core12.avg64.r2 late24.pool.r2 late24.avg64.r2 q16.full.r2 late24.avg144.r2 --split-ids "$Y/config/expand_1.json" "$Y/config/expand_2.json" "$Y/config/expand_3.json" "$Y/config/expand_4.json"
"$E002_PY" -B -m e002.inc_transitions --cases "$Y/summary/short/cases.csv" --splits "$Y"/config/expand_*.json --reference q16.pool --arms late24.pool k24.avg64 late24.avg64 q16.full core12.pool core12.avg64 late4.pool randhalf.avg64 disperse.avg64 q24.pool div.pool full.full late24.avg144 --out "$Y/summary/short-tail"
"$E002_PY" -B -m e002.inc_triage --root "$Y" --first "$Y/summary/short/cases.csv" --second "$Y/summary/short/cases.csv" --parent "$R/summary/context/cases.csv" --out "$Y/summary/triage"
"$E002_PY" -B -m e002.inc_mid_compare --root "$Y/summary" --parent "$R/summary/t2" --out "$Y/summary/mid-comparison" --arms late24.avg144 --folder short
"$E002_PY" -B -m e002.inc_geom_fuse --root "$Y" --cases "$Y/summary/short/cases.csv" --arms late24.pool q16.pool k24.avg64 late24.avg64 q16.full core12.pool core12.avg64 late4.pool randhalf.avg64 disperse.avg64 q24.pool div.pool full.full late24.avg144 --frozen "$X/summary/geom-frozen" --out "$Y/summary/geom-fuse" --ci-arms late24.pool core12.pool core12.avg64 q16.pool q16.full late24.avg64 late24.avg144 --draws 4000
"$E002_PY" -B -m e002.inc_bias --root "$Y" --out "$Y/summary/bias"
"$E002_PY" -B -m e002.inc_diagnosis --root "$Y" --fuse "$Y/summary/geom-fuse" --arms late24.pool q16.pool k24.avg64 late24.avg64 q16.full core12.pool core12.avg64 late4.pool randhalf.avg64 disperse.avg64 q24.pool div.pool full.full late24.avg144 --cases "$Y/summary/short/cases.csv" --out "$Y/summary/diagnosis"
"$E002_PY" -B -m e002.inc_diagnosis_stats --root "$Y" --fuse "$Y/summary/geom-fuse" --diagnosis "$Y/summary/diagnosis" --arms core12.pool core12.avg64 late24.pool q16.pool q16.full full.full late24.avg64 k24.avg64 late24.avg144 --refs q16.pool q16.full core12.pool core12.avg64 --cases "$Y/summary/short/cases.csv" --out "$Y/summary/diagnosis-stats"
"$E002_PY" -B -m e002.inc_gonly --root "$Y" --out "$Y/summary/gonly"
```

A8 加入 dense01 的交叉端点。首次身份检查用只读逐行脚本加一份新验收件，整理成 inc_corner_identity 后在原证据上使用 --verify。T4 的像素实测在 cascade01，A9 在 surround01。

```bash
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_score --source "$Y/dataset" --cohort "$Y/config/all.json" --tag corners --waves core01 control01 dense01 --no-parent --refs core12.pool core12.full q16.pool q16.full full.pool full.full core12.pool.r2 core12.full.r2 q16.pool.r2 q16.full.r2 full.pool.r2 full.full.r2
"$E002_PY" -B -m e002.inc_stats --cases "$Y/summary/corners/cases.csv" --out "$Y/summary/corners/paired1.csv" --arms core12.pool core12.full q16.pool q16.full full.pool full.full --refs core12.pool core12.full q16.pool q16.full full.pool full.full --split-ids "$Y"/config/expand_*.json
"$E002_PY" -B -m e002.inc_factor --cases "$Y/summary/corners/cases.csv" --out "$Y/summary/corners/interaction1.csv" --factors QR --arms core12.pool core12.full full.pool full.full --split-ids "$Y"/config/expand_*.json
"$E002_PY" -B -m e002.inc_stats --cases "$Y/summary/corners/cases.csv" --out "$Y/summary/corners/paired2.csv" --arms core12.pool.r2 core12.full.r2 q16.pool.r2 q16.full.r2 full.pool.r2 full.full.r2 --refs core12.pool.r2 core12.full.r2 q16.pool.r2 q16.full.r2 full.pool.r2 full.full.r2 --split-ids "$Y"/config/expand_*.json
"$E002_PY" -B -m e002.inc_factor --cases "$Y/summary/corners/cases.csv" --out "$Y/summary/corners/interaction2.csv" --factors QR --arms core12.pool.r2 core12.full.r2 full.pool.r2 full.full.r2 --split-ids "$Y"/config/expand_*.json
"$E002_PY" -B -m e002.inc_corner_identity --root "$Y" --verify
"$E002_PY" -B -m e002.inc_corner_strata --folder "$Y/summary/corners" --out "$Y/summary/corner-strata"
"$E002_PY" -B -m e002.inc_exit --root "$Y" --frozen "$X/summary/geom-frozen" --out "$Y/summary/exit" --draws 4000 --seed 42
"$E002_PY" -B -m e002.inc_cascade_check --root "$Y" --stage cascade01 --native-stage core01 --exit "$Y/summary/exit" --out "$Y/summary/cascade"
"$E002_PY" -B -m e002.inc_cascade_outcomes --root "$Y" --out "$Y/summary/cascade-outcomes"
```

```bash
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_surround_check --wave surround01
"$E002_PY" -B -m e002.inc_surround_stats --root "$Y" --out "$Y/summary/surround-stats"
BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$E002_PY" -B -m e002.inc_guard_band --root "$Y" --lock "$W/config/t6-sensitivity.json" --out "$Y/summary/guard-band"
```

## W 的候选、隔离与复算

W 对 T5 沿用 Y 核验过的早退实现。先固定 `config/preregistered.json` 和 `provenance/expansion`。选择和提取的入口分别为 `e002.inc_expand lock` 与 `materialize`。给出原始锁命令和通过质检的一次提取命令，**这两条不直接相连**。原始锁因近重复被拒，三份被拒的清单位于 W/dataset-failed-01 至 03。实际重锁时在原始锁命令上增加 `--retry-qc <失败目录>/.expand-staging/data/qc.json --retry-qc-sha256 <对应SHA256>`。失败链中的各次哈希见[记录](INCREMENT.md)。重新锁时原目录须先完整保留，所有旧工件、先前隔离的组和对应的失败清单均不作查询来源。原始提取用5个并行工作进程，其余用18个。W 的 T6 补充条件另记在 `config/t6-sensitivity.json`。训练、蒸馏、同品或跨品复查均未授权。

```bash
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_expand lock --parent "$P" --previous "$X/dataset" b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e --previous "$Y/dataset" 96d3b6ce16b3d6d14abe6a884008ba90c7c933a8858450f8743e37283d3a3f7c --run "$W/dataset" --batches 10 10 10 10 10 10 --candidate-file "$W/config/preregistered.json" --candidate-sha256 99d6e5b796ee08e900a5e22c21e4c4d41a41179ca036d5e9ba4864dc467e530b
"$E002_PY" -B -u -m e002.inc_expand materialize --parent "$P" --previous "$X/dataset" b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e --previous "$Y/dataset" 96d3b6ce16b3d6d14abe6a884008ba90c7c933a8858450f8743e37283d3a3f7c --run "$W/dataset" --lock-sha256 1294c9ba3b7088d1757d96e464fe0f7f31f2a03bfaa28e5c35ba7a752cceb165 --workers 18
"$E002_PY" -B -m e002.inc_freeze && "$E002_PY" -B -m e002.inc_check_pixels --source "$W/dataset"
```

单独查 W 的数据证据可只读执行下面的块。

```bash
cd "$W/dataset/data"
sha256sum MANIFEST.sha256
sha256sum --check --quiet MANIFEST.sha256
cd - >/dev/null
```

下面列出 W 的直接几何分支与缓存核验命令。W/core01 先独立做两套支持下的五个冻结输入并保存特征，W/control01 读同一批特征做 DIV 和双全。第16块早退另从像素开始，不从资格对照的特征库取待检向量。涉及原输出目录的命令用于查证，未改路径时不要在原目录重跑。

```bash
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_check_pixels --source "$W/dataset" --cache "$W/cache" --support R1
"$E002_PY" -B -m e002.inc_direct --source "$W/dataset" --cache "$W/cache" --cohort "$W/config/all.json" --support R1 --models qwen --tag direct
"$E002_PY" -B -m e002.inc_search direct --source "$W/dataset" --cache "$W/cache" --cohort "$W/config/all.json" --support R1 --out "$W/summary/g7direct1"
"$E002_PY" -B -m e002.inc_check_pixels --source "$W/dataset" --cache "$W/cache" --support R2
"$E002_PY" -B -m e002.inc_direct --source "$W/dataset" --cache "$W/cache" --cohort "$W/config/all.json" --support R2 --models qwen --tag direct2
"$E002_PY" -B -m e002.inc_search direct --source "$W/dataset" --cache "$W/cache" --cohort "$W/config/all.json" --support R2 --out "$W/summary/g7direct2"
```

W 的原始生成、定位和早退按下列顺序核对。mode 为 frozen 时 X 的校准表始终外置。三类评分、重定门、保护带、独立实际回答分别保存，禁止把表中所有策略相加当作独立生成。T7 用 Y 和 W 自己的原始回答，短输入的锚评分来自 X。

```bash
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_score --source "$W/dataset" --cohort "$W/config/all.json" --tag short --waves core01 control01 --no-parent --refs q16.pool core12.pool core12.avg64 late24.avg64 q16.pool.r2 core12.pool.r2 core12.avg64.r2 late24.avg64.r2
"$E002_PY" -B -m e002.inc_stats --cases "$W/summary/short/cases.csv" --out "$W/summary/short/paired1.csv" --arms core12.pool late4.pool q16.pool late24.avg64 core12.avg64 full.full div.pool --refs q16.pool core12.pool late4.pool core12.avg64 --split-ids "$W"/config/expand_*.json
"$E002_PY" -B -m e002.inc_stats --cases "$W/summary/short/cases.csv" --out "$W/summary/short/paired2.csv" --arms core12.pool.r2 late4.pool.r2 q16.pool.r2 late24.avg64.r2 core12.avg64.r2 full.full.r2 div.pool.r2 --refs q16.pool.r2 core12.pool.r2 late4.pool.r2 core12.avg64.r2 --split-ids "$W"/config/expand_*.json
"$E002_PY" -B -m e002.inc_transitions --cases "$W/summary/short/cases.csv" --splits "$W"/config/expand_*.json --reference q16.pool --arms core12.pool late4.pool late24.avg64 core12.avg64 full.full div.pool --out "$W/summary/short-tail"
"$E002_PY" -B -m e002.inc_geom_fuse --root "$W" --cases "$W/summary/short/cases.csv" --arms core12.pool late4.pool q16.pool late24.avg64 core12.avg64 full.full div.pool --frozen "$X/summary/geom-frozen" --out "$W/summary/geom-fuse" --ci-arms core12.pool late4.pool --draws 4000
"$E002_PY" -B -m e002.inc_exit --root "$W" --frozen "$X/summary/geom-frozen" --out "$W/summary/exit" --draws 4000 --seed 42
"$E002_PY" -B -m e002.inc_diagnosis --root "$W" --fuse "$W/summary/geom-fuse" --arms core12.pool late4.pool q16.pool late24.avg64 core12.avg64 full.full div.pool --cases "$W/summary/short/cases.csv" --out "$W/summary/diagnosis"
"$E002_PY" -B -m e002.inc_diagnosis_stats --root "$W" --fuse "$W/summary/geom-fuse" --diagnosis "$W/summary/diagnosis" --arms core12.pool late4.pool q16.pool late24.avg64 core12.avg64 full.full div.pool --refs core12.pool q16.pool full.full core12.avg64 --cases "$W/summary/short/cases.csv" --out "$W/summary/diagnosis-stats"
"$E002_PY" -B -m e002.inc_cascade_check --root "$W" --stage cascade01 --native-stage core01 --exit "$W/summary/exit" --out "$W/summary/cascade"
"$E002_PY" -B -m e002.inc_cascade_outcomes --root "$W" --out "$W/summary/cascade-outcomes"
BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$E002_PY" -B -m e002.inc_guard_band --root "$W" --lock "$W/config/t6-sensitivity.json" --out "$W/summary/guard-band"
"$E002_PY" -B -m e002.inc_one_call --root "$W" --calibration "$X" --out "$W/summary/one-call"
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_one_call --root "$Y" --calibration "$X" --out "$Y/summary/one-call"
```

## 文字读者干预

K7 在 X 的 readout01。各模型8片，工作进程分别为 e002.inc_text_source，按监控日志核对原答、匹配位置的 N′ 及所有 SDPA 改动。以下命令在新输出路径使用。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_text_source_check --source "$X/dataset" --runs "$X/work/readout01"/* --out "$X/summary/text-source"
"$E002_PY" -B -m e002.inc_text_estimate --root "$X" --out "$X/summary/text-effects"
```

## 加回48个参考行和三种按题分配

T9 的两次联结都使用本池的 X 冻结校准与已验收的实答。T10 只在 Y 上事后联结，由汇总脚本的 `Bundle.triage` 复核，不在 W 重试。早退结果 screen 表内的 saved_binary 以工件对为抽样单位，value 是跳过的次数除以2。W 两套支持分别跳过681、666次，每套有2160张图。随机对照匹配二元调用次数，未匹配追问或视觉塔开销。

```bash
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_exit76 --root "$Y" --out "$Y/summary/exit76"
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_exit76 --root "$W" --out "$W/summary/exit76"
```

## 不带标签的28行候选

```bash
python3 -B -m e002.inc_candidate --verify results/increment
```

以上仅需 Python 标准库。重放文件记录 W 实际的全部16条异常损失、16条正常误报消除及每个折的一条例子，共68条。audit_m 是常调时的对照分数。停止时不许传入。两份 CSV 的文件哈希、行数与 `manifest.json` 对齐，逐条算早退、原门与常调。规则的中位数等值继续，最终门相等不报警，两个标准差均用总体定义。折参数文件是用 X 的其他17品各20件正常件计算的。产品名和支持号只用于事前锁定研究中的某一折，不能在运行时根据结果挑折。新产线如何定门尚未验证。

在另有授权的 GPU 进程中，接口如下。菜单由可见题面提供，值是 [questions.py](e002/questions.py) 中的八类代码和无缺陷代码。单测核对接口，已比过 W 全2160图的题面与36组实际校准值。真实前向用 [inc_cascade](e002/inc_cascade.py) 和 [inc_hot](e002/inc_hot.py) 的实现，薄封装本身仅做 CPU 模拟。函数只返回原始文字、外部报警与报警时的外部位置。

```python
from pathlib import Path
from e002.inc_candidate import folds, prepare_reference, inspect_image
from e002.qwen import QwenHost

def setup(held_product, support, normal_image):
    rule = folds(Path("results/increment"))[held_product, support]
    host = QwenHost()
    ref = prepare_reference(host, normal_image)
    return lambda query_image, menu: inspect_image(host, query_image, ref, menu, rule)
```

入口不收工件号、真值、掩码或 AD 张量。调用者仍需给出原协议下正常参考与题目。只复用正常图特征，不复用待检图分数。热支持计时从完成 CPU 预处理起，下文以 T8 的详细边界为准。

## 核心、外围与更换支持

A10 的 Graft 在 Y 的 carrier01，32个分片。对三种选区分别检查稠密端点广播、移植身份和全程指纹。J10 的两次 switch01 使用独立队列，各16个分片，用 X 的标定表恢复四因素端点。历史命令以执行时的实际输出路径列出。复算时显式改用空目录。若依赖前置汇总的 `--root` 读取 `summary`，保持同样的相对结构。

```bash
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_carrier_check --wave carrier01
"$E002_PY" -B -m e002.inc_carrier_stats --root "$Y" --out "$Y/summary/carrier-stats"
"$E002_PY" -B -m e002.inc_switch_check --root "$Y" --stage switch01 --out "$Y/summary/switch"
"$E002_PY" -B -m e002.inc_switch_stats --root "$Y" --frozen "$X/summary/geom-frozen" --out "$Y/summary/switch-stats"
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_switch_check --root "$W" --stage switch01 --out "$W/summary/switch"
"$E002_PY" -B -m e002.inc_switch_stats --root "$W" --frozen "$X/summary/geom-frozen" --out "$W/summary/switch-stats"
```

A10 的 effects 里 reference=delta 是完整支持减16池，mask=V-B 扣盲坐标。四个混合端点的顺序按 before/after，删去异常核时看 VV→NV 的 Yes→No。J10 的 effects 里 factors=SRGC 是分别改选格、读取、几何和校准。C=both 表示枚举两端，reference 为空的 estimate 是绝对报警翻转比例，有 reference 才是差。path_sum 按切换顺序平均后是从 R1 到 R2 的净报警件数贡献。

## 票区内外与全局成像

K8 的 U=0 是剩余格用正常替身，U=1 是沿用受体。验收后看 region-stats/effects.csv 的 menu=mean、subset=all，区分 f、net、response 和未校正的读数。N1 的 photometry/main.csv 按品机等权，逐相机表可以按 n 另行合并。Y 的第一次尝试在写出数据前终止，第二次使用同样的输入和程序。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_region_check --source "$X/dataset" --runs "$X"/work/region01/* --out "$X/summary/region"
"$E002_PY" -B -m e002.inc_region_stats --root "$X" --out "$X/summary/region-stats"
for d in "$X" "$Y" "$W"
do
    export E002_RUN="$d"
    "$E002_PY" -B -m e002.inc_photometry --root "$d" --out "$d/summary/photometry"
done
```

N2 和 N3 共用执行入口。把 `geom-frozen` 的 X 冻结标定与每批 `geom-fuse` 原始分分别对照，Y/W 复算完整的 m 与组合分和报警。N4 独立只读 X 的像素与 N1 的成像偏离，输出每件每臂的像素指纹和有效性。

```bash
for d in "$X" "$Y" "$W"
do
    export E002_RUN="$d"
    "$E002_PY" -B -m e002.inc_natural --root "$d" --x "$X" --out "$d/summary/natural"
done
export E002_RUN="$X"
nice -n 15 "$E002_PY" -B -m e002.inc_tone --root "$X" --out "$X/summary/tone"
```

`natural/days-time.csv` 的 product=all 是所有品机，time_auc 取较晚的一端为正，V_later 是 V 全晚于 N 的品机数。days-main 的 scope=same、m60、m10 各自用同一可比品机不限日期的所有交叉作基线。straddle-main 的主读行为 fixed=V、matching=all、subset=all、signal=f28-ffull，先看两个 f 的绝对胜率再看差。g16 与 m28 外部组合记 f28，f88、ffull 同理。均未执行早退。

N5 复用 X 的 tone/proof.jsonl 核对四种数值路径，BF16 按实际视觉塔输入反算。N6 只读 R1、R2 的 qwen 缓存，先核 `summary/direct{,2}/audit.json` 逐图文件哈希，重算 g16.4 确认原端点。每个 V 对照同品机全部 N，前7块只有窗内读取。主结果取 corner、clear、auc_h7_mean。clear_windows 的 all 用该 V 自己的全部无接触窗口。

```bash
export E002_RUN="$X"
nice -n 15 "$E002_PY" -B -m e002.inc_tone_float --root "$X" --out "$X/summary/tone-float"
for d in "$X" "$Y" "$W"
do
    export E002_RUN="$d"
    "$E002_PY" -B -m e002.inc_outside --root "$d" --x "$X" --out "$d/summary/outside"
done
```

## 热支持的实测边界

W 的 hot01 取第1和第6批相同工件，支持分别为 R1、R2。16分片，每个分片在本卡先做强制双问热身，再做4个自然循环。每个待检图对应的10条路径在该卡打乱、倒序、再打乱，记录三次同步起止、MLLM 返回和字面响应。输入是 CPU 已预处理的 BF16 patch 张量。每次独立拷贝并重算塔与匹配，在主机上得到最终报警和需追问的答案后才停。证据编码和文件写入处于计时外。所有时间单位为毫秒，先取每图三次的中位数，再跨图汇总。两参混合表重复同一批工件，按品类整体重抽。对照 mean 与 p95 的差需分开判读。

```bash
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_hot_check --root "$W" --stage hot01 --out "$W/summary/hot"
```

原始条件见 `W/config/t8-protocol.json`，建库与热身见每片 `provenance/hot.json`，实测顺序和回答见 `answers/hot.jsonl`，验收后逐请求见 `summary/hot/timings.csv`，逐图见 `cases.csv`。各片 `logs/latest.json` 保留启动记录与采样占用。各路径 first、末项、步数与原始控制按完整题号核实。没有从行数外推吞吐。

## 固定成像偏差

先复现 N5 的 900 个原图处理器指纹。固定变换在同一 672² 原图的三通道分别围绕各自均值乘 0.90，按原预处理器实测归一化、转 BF16。每个通道先在格内还原均值和方差，再用全方差公式合成帧内总体标准差。剂量统计与逐图指纹由下列命令生成。

```bash
export E002_RUN="$X"
nice -n 15 "$E002_PY" -B -m e002.inc_gain_input --root "$X" --out "$X/summary/gain-input"
```

`gain01` 在两参、两模型内逐题重建四种物理状态。校准和主读对照仍从 X 已验收原件表取得。角落实验使用同一原件指纹，先以原 RGB 换角和 BF16 换角两种方法逐位核对。含有标注的格只在 CPU 读表时确定，原生选格和回答都不读取。

```bash
"$E002_PY" -B -m e002.inc_gain_check --root "$X" --stage gain01 --out "$X/summary/gain"
"$E002_PY" -B -m e002.inc_gain_stats --root "$X" --out "$X/summary/gain-stats"
"$E002_PY" -B -m e002.inc_corner_input --root "$X" --out "$X/summary/corner-input"
"$E002_PY" -B -m e002.inc_corner_check --root "$X" --stage corner01 --out "$X/summary/corner"
"$E002_PY" -B -m e002.inc_corner_stats --root "$X" --out "$X/summary/corner-stats"
```

角落证据对应 `corner01`。看 `X/summary/corner/cases.csv` 里的 view_id、cell、donor、origin、shard、line 与 row_sha256，可以逐份回到 `work/corner01/<shard>/answers/corner.jsonl`。干预前后同图、同位置、实答复用以实际行和嵌入为准。核内窗摘要来自原图，角窗摘要来自异件原图，并对回两套支持的全局注意力之前表示。相同角落没有制造出新的改动。

## 视觉塔外围与语言模型内读图

运行分别对应 X 上的 `field01`、`crop01`、`wordpart01`、`cell01`。验收完整基线、混合输入、原题、供体循环和全量清单后，分别计算成对反向、分品及主要切片。S5 含实际裁窗和完整塔数值控制，不以记录中的诊断总耗时估算候选性能。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_field_check --source "$X/dataset" --runs "$X"/work/field01/* --out "$X/summary/field"
"$E002_PY" -B -m e002.inc_field_stats --root "$X" --out "$X/summary/field-stats"
"$E002_PY" -B -m e002.inc_crop_check --root "$X" --stage crop01 --out "$X/summary/crop"
"$E002_PY" -B -m e002.inc_crop_stats --root "$X" --out "$X/summary/crop-stats"
"$E002_PY" -B -m e002.inc_wordswap_check --source "$X/dataset" --runs "$X"/work/wordpart01/* --out "$X/summary/wordswap"
"$E002_PY" -B -m e002.inc_wordswap_stats --root "$X" --out "$X/summary/wordswap-stats"
"$E002_PY" -B -m e002.inc_intercell_check --source "$X/dataset" --runs "$X"/work/cell01/* --out "$X/summary/intercell"
"$E002_PY" -B -m e002.inc_intercell_stats --root "$X" --out "$X/summary/intercell-stats"
```

最后的 `entry01` 只核实公开接口在 W 两参的六类原请求上与 T8 完全相同，不作独立抽样。

```bash
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_candidate_check --root "$W" --stage entry01 --out "$W/summary/entry"
```

## 裁窗数值控制、新网格与前后换序

S7 固定 12 个局部窗，X/crop01 是数值误差及重复输出核对的来源，对应 summary/crop。重算时保留各自的真实窗数，补空窗直到第31块结束。每片首对在同样的空位另给一组非零填充值。验证第31块、回填后的终点、补窗变值、实答与复用可追溯后，查看 `summary/pad/drift.csv`、`paired.csv` 与 `main.csv`。Z2 用全长投影重排，O4 只在预填充时处理待检行。新网格保留位置和覆盖区域的两种口径，不能把锚点当全部物理覆盖。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_pad_check --root "$X" --stage pad01 --out "$X/summary/pad"
"$E002_PY" -B -m e002.inc_regrid_check --root "$X" --stage regrid01 --out "$X/summary/regrid"
"$E002_PY" -B -m e002.inc_regrid_stats --root "$X" --out "$X/summary/regrid-stats"
"$E002_PY" -B -m e002.inc_cycle_check --root "$X" --stage cycle01 --out "$X/summary/cycle"
"$E002_PY" -B -m e002.inc_cycle_stats --root "$X" --out "$X/summary/cycle-stats"
```

### 固定12窗的独立复验与时间边界

S7 的主判据由 `inc_pad_stats` 重读 S7/S8 的签名表。按品重抽时每一批仍用该批其余产品的全部正常件校准，用相同权重重算微小件检出。微小件为补充端点。S8 各池沿用 X 的相同规则和单件测量。W 时测还依赖 W 的原接口与支持记录，只有完整质量验收后才能跑，每条计时都核验输入与完整回答。每个曝光的图都比较四臂，按图取三次中位。用实跑波次的源码归档核对各自版本。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_pad_stats --root "$X" --out "$X/summary/pad-stats"
export E002_RUN="$Y"
"$E002_PY" -B -m e002.inc_pad_check --root "$Y" --stage pad01 --out "$Y/summary/pad"
"$E002_PY" -B -m e002.inc_pad_stats --root "$Y" --out "$Y/summary/pad-stats"
export E002_RUN="$W"
"$E002_PY" -B -m e002.inc_pad_check --root "$W" --stage pad01 --out "$W/summary/pad"
"$E002_PY" -B -m e002.inc_pad_stats --root "$W" --out "$W/summary/pad-stats"
"$E002_PY" -B -m e002.inc_visual_cost_check --root "$W" --stage visualcost01 --out "$W/summary/visual-cost"
```

### 图像反放、格内更新和分支干预

以下均在 X。三项不改变正常任务的评分。反放、重复或异常供体行只作响应。L9 按模型分片，每片两套支持，其他两项按支持分片。模板仍指定第一幅正常。L9 输入共16种，A/B 是 R1/R2，V/N 本对，D/E 同品同机位后继对。看 `summary/ownership-stats/main.csv` 的 effect，F 表示待检放 V 相对放 N，B 表示第一槽放 V 相对放 N。m 只在同一模型内作差，Yes 按首 token。product 的正负是该品内均值。`pairs.csv` 的 gate 沿用正向原门，不给反放图赋真值。

Z3 原臂与 Z2 同一端点，分批重估对比沿用同一套函数。短段在回到全局层前均恢复原行数。`block_rows` 为干预的14块各自输入的行数，`layer_inputs` 为32块合计，跳段的14块不产生行数。M7 的每张图都算所有原投影。对照表 `summary/mlp/cases.csv` 的 shard、line 和 row_sha 对应 `work/mlp01/<分片>/answers/mlp.jsonl`，distance 记录对应 `provenance/distance.bin` 的位置及字节指纹。每项为 little-endian float32，按 H31、H32 的顺序各576×4个子块距当次支持同位置的余弦距离。所有掩码配对在 CPU 读出。MLP 钩子的层内摘要抽取所有行的8列，末端哈希覆盖完整张量。

```bash
export E002_RUN="$X"
"$E002_PY" -B -m e002.inc_ownership_check --root "$X" --stage ownership01 --out "$X/summary/ownership"
"$E002_PY" -B -m e002.inc_ownership_stats --root "$X" --out "$X/summary/ownership-stats"
"$E002_PY" -B -m e002.inc_bypass_check --root "$X" --stage bypass01 --out "$X/summary/bypass"
"$E002_PY" -B -m e002.inc_bypass_stats --root "$X" --out "$X/summary/bypass-stats"
"$E002_PY" -B -m e002.inc_mlp_check --root "$X" --stage mlp01 --out "$X/summary/mlp"
"$E002_PY" -B -m e002.inc_mlp_stats --root "$X" --out "$X/summary/mlp-stats"
```

### 支持配准和投影对照

都使用 X 的两套支持。N9 支持向待检移 d 的正向臂记10，01 是待检移 −d，11 是两图都移，10 和 01 在图像中心的相对位移相同。rev 只将支持移 −d，grid14 将 d 各轴取最近14的倍数，半格取偶数。只在 `shift-input/audit.json` 的 gate 成立时派发。检查 `shift-stats/blocks.csv` 的多臂共同可读小块、`dose.csv` 的实际物理改变件数、`decision.csv` 的原门与方向。重抽使用 [共同读数函数](e002/inc_binary_contrasts.py)，`batch` 按当批其他17品重估，`fixed` 使用同支持同批最初原样的中心、尺度与门；B8 只用 m。这里的 fixed 与 W 上沿用 X 340个正常件的门不同。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_shift_input --root "$X" --out "$X/summary/shift-input"
"$E002_PY" -B -m e002.inc_shift_check --root "$X" --stage shift01 --out "$X/summary/shift"
"$E002_PY" -B -m e002.inc_shift_stats --root "$X" --out "$X/summary/shift-stats"
```

B8 复用 M7 原样输出。支持16行和 AD 第一次的全部查询行按连续 BF16 字节留在 `work/mlp01/<分片>/provenance/baseline/<哈希>.bf16`，第二次核对完整原向量哈希。原生用 `cache/features/qwen/<键>.pt`。先用设计器生成全量输入和诊断，独立按本件同机位的支持和后继异品重建五臂。掩码和另一侧只用于辅助诊断。生成只接收该次固定参考、已核实的12行和原题。`rows.bin` 的每一份记录按 a、r、p、s、f 存 5×12×3,584 个 BF16；分组索引 `inputs.jsonl` 内 offset、length 是字节数。a 是 M7 的原样端点。f 只作错配对照，使用的正常图有可能来自计分折留出品，读数是固定供体分配条件下的干预结果。

```bash
"$E002_PY" -B -m e002.inc_subspace_design --root "$X" --out "$X/summary/subspace-design"
"$E002_PY" -B -m e002.inc_subspace_verify --root "$X" --out "$X/summary/subspace-proof"
```

只对 `subspace-proof/audit.json` 的 gate 为真的模型派发。有模型通过才使用后两条。若仅有一个模型，跳过模型间差异列。

```bash
"$E002_PY" -B -m e002.inc_subspace_check --root "$X" --stage subspace01 --out "$X/summary/subspace"
"$E002_PY" -B -m e002.inc_subspace_stats --root "$X" --out "$X/summary/subspace-stats"
```

### W 只换第一张的两个入口

L10 按每个品机有至少两对的缺陷代码分配。先由 [charge_design](e002/inc_charge_design.py) 验收。用 `eligible_ids(Path(W))` 返回的265个受体编号在 `charge01` 内按模型各分8片，每个受体都走同品机全部供体。Worker 为 `e002.inc_charge`，`--model ad` 和 `--model qwen` 分开。原生每一个 D 或 E 都完整重算选择，AD 对同一个第二张图调用两次配对塔。二位代码首位管第一张的普通576行，末位管两组比较行，1 为同对异常 D，0 为同对正常 E。AD 去比较及原生不做中间两格。真实题干和第二张图不动。每个分片首个组合的所有输入重装并核对答案。每个组合有两道题、每模型每题6种输入。

```bash
export E002_RUN="$W" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_charge_design --root "$W" --out "$W/summary/charge-design"
"$E002_PY" -B -m e002.inc_charge_check --root "$W" --stage charge01 --out "$W/summary/charge"
"$E002_PY" -B -m e002.inc_charge_stats --root "$W" --out "$W/summary/charge-stats"
```

`charge/cases.csv` 的键是受体 pair_id、donor_id、role、route、cell。分片、行号及 SHA 定位到 `work/charge01/<分片>/answers/charge.jsonl`。主表每个品机的有序供受组合等权。附属表每个品机内各无序代码对等权，检查 AA、BB 对 AB、BA 的差。小组保留分母，缺少独立品机不据方向做推断。供体 E、D 的读出在同一组合内比较，供受互斥。

### X 禁止跨窗读取特定区域

N10 兼 S9，只在 X 的 `shift-stats/audit.json` 的 promote 为假时进入。T 是把触标格膨胀一格后触及的所有整窗，P 是同形平移、不重叠且在本次正常支持上选得的匹配区，U 是其余窗。掩码用于离线构造试验，研究响应，不作候选。用 `e002.inc_isolate_input.eligible_ids(Path(X))` 返回的351对，`isolate01` 队列按 `--model qwen/ad` 和 `--support R1/R2` 四种组合各8片，模块 `e002.inc_isolate`。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_isolate_input --root "$X" --out "$X/summary/isolate-input"
"$E002_PY" -B -m e002.inc_isolate_check --root "$X" --stage isolate01 --out "$X/summary/isolate"
"$E002_PY" -B -m e002.inc_isolate_stats --root "$X" --out "$X/summary/isolate-stats"
```

`work/isolate01/<分片>/provenance/separation.jsonl` 记录每件的分段、恢复顺序、H7 清零核验与改动格位图，`answers/isolate.jsonl` 记录每次作答。正常支持全程不变。00 的原答按 N7 同一路径复核，表中一次计入，a 只限读出，t、p 在第8、16、24、32块分别隔离 T、P，rt、rp 与 t、p 具有相同重排但不分段。U 内的候选排名与 g16 按剩余格重新生成。技术表的每个十六进制位图只含 U 上变化的格，最低位对应原栅格0。分组剂量与作答差分别见 `isolate/dose.csv`、`isolate-stats/dose.csv`。所有比例都按有效工件对，重复抽中的品类依其重复数重算总分母。冻结门仍用其他17品的340个原始正常分数。

### X 的方向与行内关系

两项使用 M7 已验收原样端点，经 B8 设计索引与独立复核绑定。只读取原生分支的 a。B8 其余干预是否值得实答不影响两项执行。下面查验命令均需已完成的对应阶段。B9 预检未通过，未派 gram01。保留原验收目录，按 B10 有约束补全，查看 `summary/gram-complete/audit.json` 的 gate 后才运行 gram02。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_gram_input --root "$X" --out "$X/summary/gram-input"
"$E002_PY" -B -m e002.inc_gram_input --root "$X" --out "$X/summary/gram-complete" --complete
"$E002_PY" -B -m e002.inc_gram_check --root "$X" --stage gram02 --out "$X/summary/gram"
"$E002_PY" -B -m e002.inc_gram_stats --root "$X" --out "$X/summary/gram-stats"
```

B9 只做几何，B10 用 X 全360对，按 `--support R1` 和 `--support R2` 各8片，模块 `e002.inc_gram`。每组在 `summary/gram-complete/packets.bin` 的 offset 是字节偏移，先存15,464字节的完整包，再存15,200字节的逐行包。均为小端 FP32。前部是3,584项均值、12×17个系数。尾部是 G 的78个下三角或12个对角元素。共用基和正交补在 CPU 上用 FP64 计算。g 和 d 共用种子42，h 和 e 共用种子43。每个种子在所有输入上固定。共享的16行原始正常池、选格地址、问题和解码配置未计入传输包。

U1 使用 `e002.inc_shared.job_ids(Path(X))` 的分片顺序，`shared01` 两套支持各9片。模块 `e002.inc_shared` 只对冻结模型中当前视图的12行输入求导。候选梯度从 `work/shared01/<分片>/provenance/gradients.bin` 的 offset 读取12×3,584项小端 FP32，偏移及原问题在 `provenance/activation.jsonl`，每行物理剂量与查询恢复到 BF16 后的完整哈希也在那里。`answers/shared.jsonl` 含实际答案，原题原样经对齐复用，每片首对复放。两者提名时都用受体原题，异件梯度用受体所指的目标。它不构成可直接使用的决策器。

```bash
"$E002_PY" -B -m e002.inc_shared_input --root "$X" --out "$X/summary/shared-input"
"$E002_PY" -B -m e002.inc_shared_check --root "$X" --stage shared01 --out "$X/summary/shared"
"$E002_PY" -B -m e002.inc_shared_stats --root "$X" --out "$X/summary/shared-stats"
```

`shared/cases.csv` 中，b、t、l 依次为二元、类型、位置，ts 与 ls 是循环左移的菜单。score 是正确项减竞争项的 logsumexp，异常选择题去掉无缺陷竞争项；separation 则是所有具体项的 logsumexp 减无缺陷项，二元时固定取 Yes 减 No。a 原样，干预名末尾加减表示正反旋转。字首 d 表示异件控制，j 表示三项合向。主表的 effect 是正减反的半差，corrected 再减异件半差，实答救回、丢失是正向与原样的成对比较。

实答表 `shared-stats/answers.csv` 还列出从 a 到当前输入的16项互斥转移。none 表示二元 No 或选择无缺陷，优先计入该列，故 N 的 none 自身就是正确项。correct 为其余正确，other 为其余可解析答案。other_option_swap 是 other→other 中更换预测字母的子集，library_first_correct 只计库首 token 命中。汇总前核查 `shared/audit.json` 提名与生成的首步差异和剂量。

### 首层高增益方向的对照

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_axes --root "$X" --checkpoint "$R/summary/checkpoint" --out "$X/summary/axes"
```

`columns.csv` 是零基列号，按最高增益排在前。每模型三组完整参数的 BF16 摘要与 `checkpoint/parameters.csv` 一致才继续。每件的 minimum 是剩余 Gram 矩阵最小特征值与原移植分量 Gram 的最大特征值之比，ratio 是去掉指定列后的约束 Gram 的最小、最大特征值之比。share 是指定列的差异平方范数占比。这里只查几何问题。

B9 初版预检的精确源码保存在 W 的 `provenance/charge01/source.tar.gz`。保留默认无补全模式，代码版本逐项以 `X/summary/gram-input/audit.json` 为准。B10 入口核查该审计 SHA-256 为 `cabe335d438913b9b2ff49cf490f0766c12855cb893e00ba0b269344e78869b7`，并校验两版数据包完全相同。接收方只有均值、投影系数、对角或下三角，有各自的正常池及固定种子。`inc_gram_completion.solve` 用对偶投影找最小范数中心化半正定矩阵，对偶解和原约束由 `certify` 复核。逐视图见 `gram-complete/main.csv` 的 iterations、certificate_* 和各项实测剂量。仅在此版验收过门后才作答。局部 API 在合成输入上的回归命令为 `"$E002_PY" -B -m unittest discover -s tests -p 'test_inc_gram*.py'`。

### 真正缩短格内 MLP

`compact01`，`e002.inc_compact`，全部 pair_id，按 `--support R1` 和 `--support R2` 各8片。视觉层 `e002.inc_compact_vision.patch(vi,mode,audit=True)` 在一次 `features` 调用内生效。a 原塔，b 全长均值输入，c 真短后广播，i 跳过。输入作用点为 MLP 收到的已归一化向量。c 在每层另用当前输入做一次平行全长验收，不影响主路。单独测时使用 `audit=False`。原始三问从已验收的 short 绑定，X 中 b 二元另绑定 M7，完整键包括选格、行、模板、位置、支持、问题和模型；每片首对重放。其余实际派发的回答在 `work/compact01/<分片>/answers/compact.jsonl`。每件每层的张量摘要、调用、三问模板和复用依据在 `provenance/items.jsonl`。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_compact_check --root "$X" --stage compact01 --out "$X/summary/compact"
"$E002_PY" -B -m e002.inc_compact_stats --root "$X" --out "$X/summary/compact-stats"
```

`compact/drift.csv` 记录同层投影计入的格数和误差、完整路径间的 H31、H32、merger 和入选行差异。主门为 `compact-stats/paired.csv` 的 batch_m 对应读数（`batch_hit10` 与 `batch_fp10`）。`fixed_hit10` 等为原门，仍在每次整品重抽中重新由 a 的其他品类定阈值。`decision.csv` 单列8个点估计边界和区间。

### 双状态和四个旋转位置

`pairgrid01` 用 X 全部工件，`e002.inc_pairgrid`，`--support R1` 和 `--support R2` 各8片。六臂分别提取两图，H8、H16 各重分一次。`provenance/items.jsonl` 内每张图的 `modes` 记录逐层实测行数、每窗首行哈希和分组证据，路由中的 `sources` 在两图同时进入选格步骤处计算。原样按已验收 short 的完整选格、模板和位置追溯，首对重放。新答在 `answers/pairgrid.jsonl`。层内注意力矩阵保持原尺寸。成本表不含调试验收和复算。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_pairgrid_check --root "$X" --stage pairgrid01 --out "$X/summary/pairgrid"
"$E002_PY" -B -m e002.inc_pairgrid_stats --root "$X" --out "$X/summary/pairgrid-stats"
```

`pairgrid/drift.csv` 按图像角色分开统计。支持部分每个支持图与模式只计一次，a 没有分组的字段填零。`pairgrid-stats/advantage.csv` 判断有内容依据的分组，读双参同项和三问，不能用一支的单项优势替代。若进入下一组工件，只运行选中的短臂和对应新控制，不沿用 X 的六臂入口。

### 末块注意力和 MLP 的格内写入

`terminal01` 用 X 全部工件，`e002.inc_terminal`，按 `--model qwen|ad`、`--support R1|R2` 四种组合各8片。原生共识的待检格相同，实际特征在各自塔内生成。比较编码在 AD 正常运行，去掉进入语言模型的两组100行。二元原样绑定 M7，原生三问还对回 short，分片首对重放。AD 两类选择题在此配置下重新实答。每件 `provenance/items.jsonl` 的 `offset` 在同目录 `natural.bin` 中定位 13×12×3584 个 BF16，依次为 a、A0–A3、F0–F3、J0–J3。由此在 CPU 用 FP64 重建配平角度的24臂。`distance` 在 `distance.bin` 中定位14×576×4个小端 FP32，H31、H32 后接12个自然干预读数。每件原样的前两层数组哈希须与 M7 相同。`questions` 存每臂每问的输入和复用依据，实际新答在 `answers/terminal.jsonl`。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_terminal_check --root "$X" --stage terminal01 --out "$X/summary/terminal"
"$E002_PY" -B -m e002.inc_terminal_stats --root "$X" --out "$X/summary/terminal-stats"
```

`terminal/main.csv` 报三种解析和库首 token。前缀 `combined_batches_` 指跨批合并后留品，`pool_` 为同池读点。`terminal-stats` 的 5% 与 10% 裁决均按批次分别留出每个品类，每次重抽重新标定。主效应 `loss` 为原样减真位，`net` 再减错位平均损失，`angle_net` 以反向减正向的半差替换自然损失再减错位平均。三者正值均代表正确位置有用。实答变化表以干预减原样，符号方向相反。

`trace.per_cell` 在每条证据里用 base64 存放 12×2×576 个小端 FP32，依次为四个槽合计的改动向量范数和四槽均值变化向量的范数，按栅格序。既定门仅看剂量、D 与质量等预登记项。另查 `terminal/geometry.csv` 的正反实际方向、相位间余弦与夹角差，`terminal-stats/joint.csv` 列出同件格内排序和 D 的变化方向，`rank` 的 1 表示排序受损，−1 改善，absent 无可用混合格，阈值为 10⁻¹²。角度臂的 D 在此与自然干预的减错排序交叉。三种错位有代数相关，另看每个错位的 `net1`、`net2`、`net3`。这些额外诊断不改变筛查线。

### 恢复直接行 S10 和外围方向 C1

两项使用 X 双支持、去比较 AD 与原生。每个模型每套支持各8片。先使用已有 `summary/isolate-input` 锁定的 T、P。S10 把同品机其他工件触标位置加入 P 选择，原配和互换分开。`restore01` 在 `e002.inc_restore` 以 `--model ad|qwen --support R1|R2` 接 351 件，每份清单按放置数降序再按工件号升序，轮取8片。C1 的 `recipient01` 在 `e002.inc_recipient` 同参数用 `inc_restore_input.eligible_ids` 的顺序，只复算原配。在新目录按通用队列方法重建，硬编码为相应阶段名的目录不能原地改跑。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_restore_input --root "$X" --out "$X/summary/restore-input"
# 按本节说明分片运行 restore01，验收后统计
"$E002_PY" -B -m e002.inc_restore_check --root "$X" --stage restore01 --out "$X/summary/restore"
"$E002_PY" -B -m e002.inc_restore_stats --root "$X" --out "$X/summary/restore-stats"
# recipient01 只需 S9、M7、子空间父表与上面的 restore-input
"$E002_PY" -B -m e002.inc_recipient_check --root "$X" --stage recipient01 --out "$X/summary/recipient"
"$E002_PY" -B -m e002.inc_recipient_stats --root "$X" --out "$X/summary/recipient-stats"
```

每个分片 `provenance/items.jsonl` 是每个视图的视觉验证记录。S10 的 `trials` 按 `peer` 追踪放置，空字符串是原配。`arms` 内含 U、未受改动的直接行、全图与12格哈希。相同题面、位置、嵌入在一张图内复用，下一题仍按完整键判断。旧答链接回 `isolate01`、`mlp01`。C1 的 `regions` 分为 t 和 p，`witness` 含 U 置换哈希、均值、输出剂量与重建检查，`links` 逐臂列输入、重放与别名。新答与原路复算在各自 `answers/restore.jsonl`、`answers/recipient.jsonl`。重建原始激活需从所列图像和模型复放，轻量记录不含原始张量。

S10 的 `examples` 在平均之前记录每个方向，同一工件可以反复出现。互换主估计按每条无向边内平均、再等边权，按产品重抽。`backup_status` 的 point_consistent 还需结合 `backup_and_u_robust`。`transfer_ad_robust` 和 `transfer_with_delta` 分辨互换下 AD 自身和模型间直接差。C1 的 `w` 是横向、纵向两次真实结果的均值，`changes` 只列可逐题追踪的实际臂。`n` 没有指定切向方向，其余弦占位0不参与方向比较。

### 正常支持的两条读取路径 C2

X 的 decodepath01 用 `e002.inc_decode_path`。四个 `--model ad|qwen --support R1|R2` 组合按 `inc_decode_path.ids(root,s)` 各8片。这里的 support 参数指分区来源，片内实际有六种支持。每一工件固定 C2 分区，两个原配 P 相同的有227对。自然端点 aa、cc 符合相应分区时从 S9 复用。每片首对重放，其他已见端点只做一次预填充，用长为1的生成限额走原缓存路径。核对 BF16 前五、默认首 token、平手、FP32 两候选分和最终首选，不重复算后续 token。每片首对另做同源 aa、bb、cc、dd 的钳制回放。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_decode_path_check --root "$X" --stage decodepath01 --out "$X/summary/decode-path"
"$E002_PY" -B -m e002.inc_decode_path_stats --root "$X" --out "$X/summary/decode-path-stats"
```

每片的 `provenance/items.jsonl` 内 `results[区域+端点].links[flow]` 有每条轨迹的样本哈希，覆盖全部行每行等距8列。每次钳制在线核对全部元素。`doses` 的各层四列是改变的行数、差的 Frobenius 范数和两端的范数。实际新答或重放在 `answers/decode-path.jsonl`。flow 首字母为 U 轨迹的来源，末字母为直接可见的前缀。图后文字还可以读分隔符等行。R1、R2 的同机换件是同一次对比的反向，不据此考核两参一致性。读数须先看 I，再查固定另一条路径的正反差与混接损失，最后看具体 Yes 或 No 和无效数。

### 第一次跨窗的发送者 V1

X 的 sender01 用 `e002.inc_sender`，分片及参数同 C2。对 V、N 和按同品机四对轮换的另一正常件 O 分别作接收端。固定 C2 当前对的同一个 T、P、U。R1、R2 的语言输入共用同一份待检视觉输出。AD 在另一套支持上用原 V 核实待检输出，比较行不进入语言模型。两模型都只读 U 和576个真实正常行。每套支持更换整张正常图。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_sender_input --root "$X" --out "$X/summary/sender-input"
# 依赖 S9、S10、C2 验收，先做 sender-input 再分片
"$E002_PY" -B -m e002.inc_sender_check --root "$X" --stage sender01 --out "$X/summary/sender"
"$E002_PY" -B -m e002.inc_sender_stats --root "$X" --out "$X/summary/sender-stats"
```

`sender-input/sources.jsonl` 按接收件、读出区域、模板、位置与实际向量索引已有原样端点。即使 O 自己的原分区不同，也可复用恰好相同的 U 输入。每片的 `provenance/items.jsonl` 以当前分区所属 pair_id 为键，`trace.variants` 用接收者、供体、区域、干预字母拼接。供体和接收者分别是 V、N、O 之一。键的剂量按实际旋转后数值，值按实际送进注意力的数值。输出变化只看 U。分片 `answers/sender.jsonl` 的主键首项是分区所属件对，末项是接收者自己的题号。O 的题号、真值和行内 pair_id 仍属于轮换的正常工件。汇总 `sender/cases.csv` 的 pair_id 专指分区，peer 是轮换对象的来源。两套支持、第三件和重叠接收者不新增独立样本。

`sender-stats/main.csv` 的 O.V-N 在 O 上比较 V 与 N 两个供体，F 为 m 之差，win 为严格正，W 加上半数平局。identity、swap、bothO 在原 V、N 两端比较原供体、互换供体、同时换为 O，rank 仍为严格大于。各符号直接读 T/P 后再读 E，两种胜率分母不同。统计中供体对比的 before 指减数一侧，另有原样到互换和共同换正常的转移。

### 冻结早退的真实 MLP 替换 M10

W 的 `offer01` 用 `e002.inc_offer`。从 `$W/config/all.json` 按两套支持各轮取8片，传 `--support R1|R2 --frozen "$X/summary/geom-frozen"`。每片保留 `provenance/offer.json` 的冻结门、硬件、预热和支持图指纹，每件 `answers/offer.jsonl` 一条含三轮交错两臂、题号和真实返回。c 只有继续件在第25到31块把四行均值送入 MLP，a 完整。两臂都沿 T5 判断是否继续、是否追问类型。审计投影与无报警件的附加答题放在计时段外。

```bash
export E002_RUN="$W" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_offer_check --root "$W" --stage offer01 --out "$W/summary/offer"
"$E002_PY" -B -m e002.inc_offer_stats --root "$W" --out "$W/summary/offer-stats"
```

`offer/sensitivity.csv` 为真实生成的解析复核。每臂每请求先取三轮中位数，再以相同卡、相同视图配对。全段为 CPU 处理器输出到返回的同步墙钟，另用设备事件看完整视觉段与第25块到 merger 的时间。后者在早退件不存在。`offer-stats/screen.csv` 中质量和漂移看点值，两个视觉边界与全体均时另判整品差值区间。按共同报警、共同无报警、独有报警核对生成长度及时间贡献。题面、阈值与 T5 相同，原生二元与几何共同触发，方位取几何票。

### S9 响应幅度复核 V2

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_response --root "$X" --out "$X/summary/response"
```

采用 `isolate/technical.csv` 中实际同序开通与封入的平均绝对差。只对全 U 的原生、去比较 AD 的同序读出计算 E。合并前包含 U 内每个子块。T 与 P 分别取 V 超过 N 的胜率，W 比较 V 和 N 的 T/P，均计半平。严格胜另列。图内同层比率用于消去整体倍数，不能消去纹理差、位置和局部激活尺度。相关系数逐品中心化，每次整品重抽。

### 原生信号与 AD 的分离变化 V3

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_response_cross --root "$X" --out "$X/summary/response-cross"
```

`response-cross/corr.csv` 的 signal=delta 为 V2 的异常减正常 Z，logT、logP 分别只用单个开闭区域的对内 log 差。reader=E_D、E_rank、E_yes 是上节的三个答题对比。每次整品重抽两模型及两组读出一起抽。stddiff 是按当次整品权重在各列做标准化后相减。stage 表是 AD 减原生的 Z 排对率之差，再用合并后减 H16 或 H24。

### 保持方向的收缩 V4 和全局写入 V5

X 的 magnitude01、write01 分别运行 `e002.inc_magnitude`、`e002.inc_write`。用 `inc_restore_input.eligible_ids(root)` 的原配351对，每个 `--model ad|qwen --support R1|R2` 组合各8片，派发规则同 recipient01。先建 S9、V2、M7 和 restore-input 的证据。每片首对重做已见的原端点，其他端点需题面、位置、视觉哈希和整段嵌入与 S9 一致才可复用。没有换上另一张图的任何激活。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_magnitude_check --root "$X" --stage magnitude01 --out "$X/summary/magnitude"
"$E002_PY" -B -m e002.inc_magnitude_stats --root "$X" --out "$X/summary/magnitude-stats"
"$E002_PY" -B -m e002.inc_write_check --root "$X" --stage write01 --out "$X/summary/write"
"$E002_PY" -B -m e002.inc_write_stats --root "$X" --out "$X/summary/write-stats"
"$E002_PY" -B -m e002.inc_write_profile --root "$X" --out "$X/summary/write-profile"
```

- V4 的 `provenance/items.jsonl` 中 witness 记逐图剂量、实际转角、到两端的距离及输出哈希。x 为封入，r 为同序开通，h、b 为成对收缩与对应盲方向，f、d 为固定收缩和盲方向。`magnitude-stats` 的 double 和 flat 根据真实四格拼出整对的读数。J 为 double 减 flat，J_net 再减盲差，J-half 为 J 减去原开闭差的一半。center_qwen_net 只用同品同机内原生符号有变化的贡献，分母仍为全部，未做拟合。
- V5 的 trace.s9 复原原始轨迹，trace.stages 记写入、第一次残差相加、块末、下一全局块前、最终归一化和合并的摘要。prefixes 是每个实际经过的前缀，variants 是最终 U。原始答案首键是 t 或 p，第二键的 x、r 对应汇总的 0000、1111，其余是带前导零的四位串。组合对比先在每个实际端点评分。`write-stats/patterns.csv` 的四位顺序是 0000、1100、0011、1111 的四项事件是否发生。`write-profile/zeros.csv` 列不可计算的端点。profile 的 minus 非空时按 tap 减 minus 同对求差，ad-qwen 也是同对。平均值沿用 S9 的 FP32 全张量直接归约。中位数先对每行逐分量取绝对值均值。两参 P 相同的227对，跨支持核对 U 的全部混合端点与分段哈希。

### 原生单窗发送 V6

X 的 influence01 按 `inc_influence.order(sample)` 和 `--support R1|R2` 各8片，全360对。为让实时显存验收覆盖整个分片，保留同一冻结 QwenHost，只调用视觉塔。分别记录初始化峰值、常驻模型和视觉阶段峰值，视觉峰值包含常驻模型。单幅前传的物理布局、四次 SDPA 的真实参数、所有 tap 和 merger 摘要在各片 `provenance/items.jsonl`。match 与 wrong 各用一次独立的正常支持。windows 不读标签，joint 读取 S9 的 T/P/U，仅供诊断，probes 做直接全图替换交叉检查。位置按6×6行主序编号，每窗16个合并格或64个子行。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_influence_check --root "$X" --stage influence01 --out "$X/summary/influence"
"$E002_PY" -B -m e002.inc_influence_stats --root "$X" --out "$X/summary/influence-stats"
```

`influence/scores.csv` 在验收后才将逐窗分数对齐标注。J 开头的 T/P 量是多窗整体替换，共同 U 接收。未加 J 时先对每窗单独测量，接收者为其余35个窗。all 表示每层除本图该量36窗均值，再四层等权，联合值也用单窗的除数。h7、h16、g16、g24 在每个窗内取最高四格均值。_ind 在新旧端各保持源列和及接收行和，_roll 固定支持图的 K，把每个窗内的 V 循环移32行，v_roll 单换 V 时使用待检图 K。联合 _ind 保留对整组源的总量，组内各物理窗的份额可以改变。W 得失含半平局，交集改用严格胜。物理误差按整批最大值，列误差同时报告除以实际接收行数的量。

### 直接证据与胜负余地 S10 附表

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_restore_ceiling --root "$X" --out "$X/summary/restore-ceiling"
```

`restore-ceiling/main.csv` 的 uu、ud、du、dd，前一字母是起点，后一字母是位移。open 从开通端减去位移，closed 从封入端加回位移，重计的效应统一为开通减封入。base 和 shift 各按两个交换顺序等权平均，二者相加为 uu 减 dd。无交叉实答。脚本要求两条对角和原统计一致，并在原始位置上核验 m 的符号与实际首答。

### 同区域正常方向 C3

X 的 normalaxis01 使用 `e002.inc_normalaxis`，沿用 recipient01 的351对及相同四个模型和支持组合，各8片。供体和受体的 T、P、U 一致。正常支持图重新以待检身份过塔，前缀仍为原支持，不交换语言图像行。先给该对正常件生成供体，再给异常件复用。每片首对重做原端点。每个回答只用一件待检，真实读出轨迹和旋转变体共用相同位置。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_normal_axis_check --root "$X" --stage normalaxis01 --out "$X/summary/normal-axis"
"$E002_PY" -B -m e002.inc_normal_axis_stats --root "$X" --out "$X/summary/normal-axis-stats"
```

`provenance/items.jsonl` 中 trace.donors 记实际正常工件、原视觉轨迹及所取 U 哈希。regions 下的 witness 含每方向、符号和物理行的实际几何量，按 `inc_normal_axis_op.unpack_rows` 解读。geometry 按全体接收行计资格与改对方向的比例，实际余弦均值按合格行加权。每幅图在 cases 内的自然对齐度仅取合格行，分析时每件等权。H_a 等于 ap 与 am 实测量之差的一半，changes 记录两臂的整数变动。cos_gap 为未干预时 N 余弦减 V 余弦。自然相关、方向敏感、特异性与实际收益分门判读。

### 正常图和待检图的窗外竞争 V7

X 的 compete01 运行 `e002.inc_compete`，分片与 V6 一致。V6 和 V7 使用相同的冻结原生采集实现，分别实际前传。M7 的 a 是自然输入，须复核选区、像素、支持、实际行与二元题整段嵌入。原生选择题的父来源是 short。每片首对各题再次真实生成。只让 w 和 d 读取额外邻机位的信号。正常图和待检图在原生完整尺寸下各做一次独立视觉前传，随后待检图重放第32块投影入口以后的整段。所有臂只读正常16池和原生共识12格，无语言比较行。专用诊断的完整塔、额外重放、交叉注意力和错机位成本不计作节省。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_compete_check --root "$X" --stage compete01 --out "$X/summary/compete"
"$E002_PY" -B -m e002.inc_compete_stats --root "$X" --out "$X/summary/compete-stats"
```

`provenance/items.jsonl` 的 trace 中，op 是在投影前的联合读取证书。projected、full、rows 分别是实际写入48子行、全图576行和最终给语言模型12行的摘要。questions 按题追踪别名及新答，原始新答见 `answers/compete.jsonl`。逐头量在 heads，逐格在 cells，改写前后的平方和在 doses，直接联合重算与同源校验在 checks。这里的“前后”指 BF16 舍入前后，在 attention 输出投影之前。分批留品门见 compete-stats，frozen 开头的字段使用同次抽样的 a 门。combined_batches 开头的合池门仅作描述。原生候选只看 y，其余改写均作对照。

### 外围中保留了什么具体内容 C4

使用 X 已验收的 S10 原档和清单。在 periphery01 用 `e002.inc_periphery`、`inc_periphery.order(root)` 选266件，各模型及 R1/R2 每组合8片。实际前传保留原始匹配 P 以精确对回 S10 整个视觉调用，只向有互换关系的两端发题。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_periphery_check --root "$X" --stage periphery01 --out "$X/summary/periphery"
"$E002_PY" -B -m e002.inc_periphery_summary --root "$X" --out "$X/summary/periphery-stats"
```

- `provenance/items.jsonl` 的 plans 逐项回溯 `answers/periphery.jsonl`。键按对端 pair_id、菜单、状态、question_id 排列。base 来自同品机位字典序首对的正常件菜单，shift 循环左移一个位置。判分恢复各条的实际字母和语义名。验收逐一重建模板、文字区段、三轴位置、正常图和 U 原始哈希，按配对两方向、两支持核对实际读入。
- cases 中一个位置指一个模型、支持、端点工件、对端工件、侧、题型、菜单和视觉处理。主判用严格完整字母。first、library 为只看首 token 的敏感性。全243条类型边及219条方位边用于置乱。真类相异的160、201条用于具体项比较。按题型独立用 `questions.OPTIONS` 顺序构造，最后一项为无缺陷。原始 log 概率取自实际完整菜单。置乱复用所有具体项分数，在各组重排整件标签，缺题位置不参与，绝不作两端独立打乱。edges_min、edges_max 是置乱后有效异类边数的范围。
- E 和 T 计平均差。changes 的 both 统计两端两菜单合计4个作答机会，主估计先在边内平均。both_W 是每条边的两个方向在两份菜单共4次均严格胜出。正常件的 M 也用同对异常的具体项，真实作答则仍按无缺陷计。逐端、逐菜单、逐实际状态的原始量见 `periphery-stats/examples.csv`，每件在相邻边上平均后的 E 在 `periphery-pairs.csv`。同一工件可多次参与。

### 正常图定义的跨窗共同变化 V8

V6 同次前传保存 H16，按 576×4×1280 排列。每份 BF16 原始字节在 X 外置分片目录的 `provenance/h16/<sha256>.bf16`，查询存 R1 原始前传，正常图按支持存各自的同机位版本。在不同支持及另一工件的重放中核验相同图哈希。重跑 V8 仅需已验收的上述原件和 V6、V2 的输入。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_codrift --root "$X" --out "$X/summary/codrift"
```

`influence/taps.csv` 链接900张原图的实际输出。仅 V8 按格求四行均值再单位化，V6 的 g16、h16 保持原算法。逐图各处理的36个窗分见 `codrift/windows.csv`。geometry 的 selected 在每幅图取 s 最高的12格，未送语言模型。l 保持四窗、f 保持距接收窗的棋盘距离和格内位置，允许有个别交叠；q 由本图挑格，w 用错机位挑，z 计算位移时也用错机位。e 去掉 d 与 h 的内积项。全部方向和邻居在同一次 CPU 计算中独立形成，读数统一按 V6 处理。

### C5 复用 C1 作答

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_recipient_calibration --root "$X" --out "$X/summary/recipient-calibration"
```

先验收 recipient 和 recipient-stats。分支持、批次、模型、留出品的实际阈值见 thresholds.csv，examples.csv 可对到每件。common10、endpoint10 的10代表拟合目标，留出组看实际误报。原始答题、严格胜率 672 个汇总及区间须回放。

### C6 同一第三件接收两种方向

在 X 内按 C1 的 eligible_ids 以相同参数分8片，模型 ad、qwen 各 R1、R2。精确物理命令在 cast01b.queue.json。每次调用 `e002.inc_cast --source "$X/dataset" --pairs "$E002_RUN/pairs.json" --support "$s" --model "$m"`，需有 C1 验收与 M7 输入。此处使用支持自己的分区，V1 另用 C2 锚定的共同分区。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_cast_check --root "$X" --out "$X/summary/cast"
"$E002_PY" -B -m e002.inc_cast_stats --root "$X" --out "$X/summary/cast-stats"
```

按来源对号、接收者、区域、供体和题号联合对齐，接收者 O 的题和标签属于下一对。每个原始供体均值哈希、同源 b 的剂量、选择、答案和分数须对上 C1。v、n 是整条共享方向移半数通道，均保留原转角。gram_rms 相对接收图 r，switch_rms 比切换两种供体前后的行余弦矩阵，均按 BF16 实际输入转 FP64 后逐项计算。real-blind 先分别在真盲中做 V 供体减 N 供体，最后求差。

### C7 完全原生的共同转向

steer01 用 X 的 inc_influence.order，每套支持分8片。命令 `e002.inc_steer --source "$X/dataset" --pairs "$E002_RUN/pairs.json" --support "$s"`。每张图的真实12行及四个平均向量按 op.BYTES 定长写在对应分片的 provenance/rotation.bin，位置在 items.jsonl 的 trace.offset。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_steer_check --root "$X" --out "$X/summary/steer"
"$E002_PY" -B -m e002.inc_steer_stats --root "$X" --out "$X/summary/steer-stats"
```

按实际原生 H16 和 H24 重算顺序。验收端从同支持的两层偏离缓存独立恢复，在 CPU 从原张量与均值重造所有实际读出。轴顺序 q、r、d、p、s、t，含义依次为选区、正常、选区移通道、配对空窗、选区减正常、配对窗减正常。配对窗只避开12格所在窗，未知真值。u 在源向量里指正常图的配对窗。每张图计 selector_vision 两次，另有对两张图的实际开闭、重排、H7 清零与未改动重放，均见 workers.csv。统计复用 inc_compete_stats 的逐题检查与门估计，interaction 比较不同方向的正反差。

C3 验收另有 normal-axis/joint-cases.csv 与 joint.csv。共同可转的分母从每一行 FP32 审核副本重算，取相同 U 行，T、P 各自算正常减异常。joint 的行数列合计了两个区域，三项复用这个合计，不能再按 T、P、E 相加。

### 全量回归的实跑入口

在 R 设定的环境下使用 `PILOT=$E002_RUN_ROOT/20261228T143034Z-gpu41-bb3525d0db8b4c2d8acac2c1cd2fd5f1`。下列片段在新的临时目录重跑，实际 C7 版本的记录为 R/logs/preclose-c7-unittest.log，R/logs/preclose-c7-files.sha256，X/logs/preclose-c7-archive.log。

```bash
U=$(mktemp -d "$R/tmp/regression-XXXXXXXX")
cp -a "$PILOT/data" "$U/data"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 E002_RUN="$U"
source env.sh
"$E002_PY" -B -m unittest discover -s tests -v
export E002_RUN="$X"
source env.sh
"$E002_PY" -B -m unittest discover -s tests -p 'test_inc_semtrace_x*.py' -v
```

### 两次重试与归还

C2 的 decodepath02.queue.json 两个单件重放分片均为 R2 锚点的 Qwen 原命令，`inc_decode_path_check.recovered_step` 核对独立设备、完整128路径、原80条生成及首步与混接。原 S9 和本次 C2 的差异在 decode-path/audit.json 的 recovery。C6 正式验收用 cast01b.queue.json。cast01 首次读取路径错误，未产生答案，保留失败快照。

短时间内多次接管使原有占位控制器的5次失败保护生效。decodepath02 两个任务均已完成，首次恢复超时。确认实际 GPU 空、原控制进程已退出、停用标识由这五次交接所致后，将两个标识存入 X/logs/decodepath02-gpu{0,1}.giveup，由同一自有监督进程重新占位。单卡与整波均复核新控制器，命令因恢复记录仍在返回1。再以 holds-all-1798574642253604713.json 确认8卡，原记录归档为 decodepath02-gpu{0,1}-resolved.json。资源账单联合核对以上证据。后续 [保护脚本](e002/inc_hold_recover.py) 只在本次接管的归还过程中检查新出现的标识，须同时满足自有监督进程还在、原控制进程消失、五次同 UUID 接管与对应退出记录、无其他任务等条件。未改共享监督脚本。

### C8 维持边际量，重排语言模型的跨图读取

X 用 C2 的同一分片顺序。模型 ad、qwen 各 R1、R2 分8片，在每个独立的分片目录下执行 `e002.inc_marginal --source "$X/dataset" --pairs "$E002_RUN/pairs.json" --model "$m" --support "$s"`。完整展开命令在实际派发的 marginal01.queue.json。每片首件额外重做全部四种正常端的恒等回放。所有物理位置、自然分差与解析对回 C2。两种重排仅在语言模型预填充的跨图子矩阵上执行。自然对照取 C2 的同机、异机对角项及原来那条更正后的生成。上机前用 C2 同样的33,696行结构合成两个零干预，按相同的整品抽样重算2,880个自然端点估计及区间值，最大差0，干预差全0。测试另覆盖双精度完整注意力、行配对、稀疏质量和异常退出。

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m unittest discover -s tests -p 'test_inc_marginal*.py' -v
"$E002_PY" -B -m e002.inc_marginal_check --root "$X" --out "$X/summary/marginal"
"$E002_PY" -B -m e002.inc_marginal_stats --root "$X" --out "$X/summary/marginal-stats"
```

### C9 从已验收的两次遮挡猜出来源

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_hidden_window --root "$X" --out "$X/summary/hidden-window"
```

C2 的分区、异常重放和每个物理结果按验收文件核对，V6 的16份原始窗口记录按其输入清单校验。先用 V6 原来的分区重现全部同机 g16、g24、h16 的 T/P 两侧评分，再按 C2 的固定分区重新聚合。这里的“同机”不代表两参独立抽样。switch 是 g16 到外围读出，repeat 是 R1 到 R2，矩阵 nIJ 的 0、1、2 依次为错、平、对。正常件的“对”仅表示偏好异常件的真实位置。读数不使用工件另一侧信息。

### C10 几何分歧

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$E002_PY" -B -m e002.inc_two_gate --root "$X" --out "$X/summary/two-gate"
```

核验 C9 的1,404条单件对比与全部输入摘要，再按图分别比较 g16 和 g24 两个区域差的符号。切换发生在两者严格异号时。平局不触发，调换左右候选不改变决策。分支内的 nIJ 和 C9 一致。

### V9 不复用正常图的同一子行

```bash
export E002_RUN="$X" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 8 "$E002_PY" -B -m e002.inc_distinct --root "$X" --out "$X/summary/distinct"
"$E002_PY" -B -m e002.inc_distinct_stats --root "$X" --out "$X/summary/distinct-stats"
```

从 V6 的 taps.csv 验收900个 H16 源，复核 H16 正常图与待检图标识和像素摘要。保留四子行，CPU 复算的独立近邻 h16 与原 GPU 数值最大误差 1.91×10⁻⁶，1,440组前12集合完全一致。小矩阵与4、5、8列的穷举排列逐项核对。最早三件格式预检发现工件对清单不含尺寸类别和缺陷码，改按同一件的 isolate-input 读取，两臂的几何选格均不使用这两个字段。X 的命令在统计前完成，统计还核对 C9 两端的 g16 差值和入组。

### 离线区域页

```bash
python3 -B -m e002.inc_hidden_page --verify results/increment
```

打开 [windows.html](results/increment/windows.html) 可以切换两参、两种选格、正反例与正常件。C9 的351个共同分区取自 isolate-input，逐行证实 U 正好是其余格子。12格和面积取自 V9，另按同一分区聚合全部窗，核实 g16 与 C9 一致。每件使用与 C9 相同的主分区，支持切换不更换 T、P、U。页面内没有原图，只有格子示意。生成程序核实完整性与正反向数目。另在脚本模拟的文档上逐一执行2,808种格子视图和全部筛选分支，核实网格、12个标记、表格和空结果，未作浏览器截图判读。

### C6 依赖版本和统计表复核

第一次全量验收在第9片的配置核对停下。派发后为 C8 给 inc_decode_path.py 加了可选驱动，导致共享文件版本出现变化。AD R1 的8片记录 dbcb6361…，其余24片为 5f3dcd42…。均已由归档内的原始源码核实。重建时使用 cast01b 与 steer01 的两套 source.tar.gz，限定为本次完整哈希。核验函数 [check_driver](e002/inc_cast_check.py) 要求其余 C6 依赖摘要逐个相同，检查 C6 的数据模块只从该文件导入 anchor 与 design，两个版本只有未调用的 one_image 和 run 函数可以有差异。除两函数外整份语法树逐项相同。命令行入口只在直接执行 C2 时可达。原始配置、设备与统计均保留。第三方接收路径只调用 inc_sender_input 的 cycle 和 receivers。14项针对性测试通过，包含调入驱动或改共享定义的反例。

全量统计首次在写完五表后因缺少 write_json 导入而停止。X/summary/cast-stats-noaudit 保留这次结果，修复后在正式路径按原命令重算，逐表字节相同。随后对全体增量模块做未绑定名字检查，发现 C7 统计也有同一缺失，已在验收前补入。两处都不改 GPU 代码与判据。

### C10 之后的回归口径

按上面的 CPU 全量命令，用 R/tmp/preclose-c10 作为临时目录，代码清单及日志分别是 R/logs/preclose-c10-files.sha256、R/logs/preclose-c10-unittest.log。1,172项中按条件跳过12项，CPU 小批端到端回合1,334秒。该轮执行期间先后修订 inc_cast_check、inc_cast_stats、inc_steer_stats，前述总数不覆盖后补的两项源码版本测试。C6 单项补测与 C7 在实测件上的统计另已通过。

### 运行中的证据目录

[导出脚本](e002/inc_release.py)的 `--defer` 列出本次未汇入的单元，逐项写入 manifest.json 的 deferred。已完成的结果复核时沿用该集合。中间检查可未含 account，此时没有资源总账，不能登记。登记前必须重建总账，逐个检查待纳入单元是否已有验收文件，拒绝把已有验收当成缺项。上文列的是分项执行配方，是否实际派发查对应 queue 和账户表，是否达到验收查审计文件与证据页。

### 阶段恢复点（2026-12-29 21:29 UTC）

这一版 [502 张表](results/increment/manifest.json)已包含 C1、C2、C5、C6、C7、C9、C10、V9 和 W 单图回放。校验通过，计时与四份运行的最终登记需在派发全部结束后做。C8 已派发 X 的 marginal01，源清单为 X/provenance/marginal01/source.json。恢复时先核对 X/logs/marginal01-dispatch.log 的末两项、对应 holds 证明和全部8张卡的现场，再用 [C8 两步验收](#c8-维持边际量重排语言模型的跨图读取)。不能把 GPU 作答完成当成审计通过。

运行中的脚本 [inc_dispatch](e002/inc_dispatch.py) 在每个工作线程退出时调用 [归还保护](e002/inc_hold_recover.py)，核对卡号、UUID、归属、控制进程、计算进程和显存，任何单卡异常及整批缺片都反映在相应派发日志。与研究端是否正在交互无关。访问磁盘、硬限与失败保护逻辑不因等待而取消。已完成的版本有各自的源码包，新的实测只在尚未派发的分项里选取，不能直接重放旧队列。

## 汇总、快照和二次核查

### 不需要运行机

在本实验目录执行。只用标准库，第一项校验全部 CSV 并重建第一份比较页。第二项重建区域页。第三项按固定参数重算代表件与全部早退差例，检查有无调用、报警、与始终调用相反的件。三项均不跑模型。

```bash
python3 -B -m e002.inc_compare --verify results/increment
python3 -B -m e002.inc_hidden_page --verify results/increment
python3 -B -m e002.inc_candidate --verify results/increment
```

### 执行端

工件重叠和分母核验在 `inc_release.Bundle.populations`，清单指纹与实际行数均须一致。每个方向的校验与重抽先完成，未通过的旧证据由对应更正记录解释。下面的生成命令记录首次产物构造过程，输出均用原路径。已经验收的运行用末尾验证命令复核，避免覆盖。重复分析须另建可写目录。

```bash
for root in "$R" "$X" "$Y" "$W"; do
    E002_RUN="$root" "$E002_PY" -B -m e002.inc_product_audit --root "$root" --out "$root/summary/products-v2"
done
export E002_RUN="$R"
"$E002_PY" -B -m e002.inc_account --runs "$R" "$X" "$Y" "$W" --out "$R/summary/account"
"$E002_PY" -B -m e002.inc_release --runs "$R" "$X" "$Y" "$W" --out results/increment --defer sender pad offer visual_time magnitude write_replay axis competition periphery terminal
```

补齐证据阅读页、测试与报告后，核实全体自有占位。登记用本次检查的完整绝对文件名。该命令要求原索引能从已登记记录重建，只登记四份新 Run，按各子目录生成 `MANIFEST.increment.sha256`，核验所有记录再重建 E002 下的三个实验索引。占位日志会增加，封存后需要复看设备时只读查询。

```bash
"$E002_PY" -B -m e002.inc_dispatch verify
"$E002_PY" -B -m e002.inc_close --register "$FINAL_HOLD_REPORT"
```

下列命令使用最终源码和四个目录。第一项重建所有导出表逐字节比对，后一项还重算原始证据与登记摘要。前者不能替代单个校验器对问题、输入或干预端点的验证。每个阶段的具体源码以所属派发快照为准。

```bash
"$E002_PY" -B -m e002.inc_release --verify results/increment
"$E002_PY" -B -m e002.inc_close --verify --raw
```
