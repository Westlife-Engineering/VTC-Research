# 把 E005 交给 gpu41 执行

**2026-12-15 · Tier 2，本页全部服务器命令 unverified。** 研究问题、口径及通过条件见 [PLAN](PLAN.md)。按本页与[环境接入](INTEGRATION.md)组织执行，不调用旧的一键分发器。当前只有 Windows 本地准备，未获服务器运行或 Git 提交、推送授权。

## 1　可直接发给 CLI 的委托草案

下段由研究者确认后发送。先由 Windows 在明确授权后选择性提交 E005 及入口索引，经 GitHub 合入 main。CLI 按 §2 先核对来源与 E005 目录的 Git tree ID，再将本次 fetch 的 main 完整提交固定为 PLAN_SHA。若研究者直接提供了完整提交，使用指定版本。

> 授权在 gpu41 按本手册和 PLAN、INTEGRATION 自主完成一轮 E005，最多 8 张空闲 3090、24 小时、96 GPU·h、新增磁盘峰值 60 GiB，先到即停。独立工作树，按阶段验收后继续，允许补齐调度、依赖、诊断、汇总和同协议重试，监视到收尾。保留负结果和失败证据。不得改旧树、追加调参或训练、付费、外传、提交或推送。

**规模依据（estimate）**　16×9 小试 + 631×21 开发 + (11,508 校准 + 4,891 测试)×6 或 7，合计 111,789 或 128,188 次图像与方法组合，另有分片重复建库和诊断。上一轮 [7B SDPA 缺陷 V/D](../E004-deployment-cost/results/sdpa/7B/main/memory.csv) 同卡样本每秒约 2.1–2.4 次、峰值 allocated 约 15.9 GiB。按每次 0.4–1.2 秒作初始排程假设，纯预测约 12–43 GPU·h；单卡暂按 17–23 GiB 规划（参考库最大 18,432×3,584×2 字节约 126 MiB，另有相似度分块和框架开销）。压缩逐行记录若平均 20–100 KiB 约占 2–13 GiB，另计中间件和重试。小试测实际时间、空间、显存后更新，按可用并发估计完工时间，不承诺线性加速。上述限额为建议，未沿用 E001–E004 授权。

## 2　工作树和版本

**源端 Windows**　先查分支、HEAD、工作树和差异。限定 E005 文件夹、项目 README/STATUS、实验索引、总索引。合入后核准 GitHub SHA。**目标端 gpu41**　先逐个查看相关工作树与分支。不要在旧检出切分支、pull、stash、清文件或修改旧配置。以下 Bash 只在服务器已获授权时使用。

```bash
set -euo pipefail
umask 077
BASE="$HOME/VTC-Research"
HIST_TREE="$HOME/VTC-Research-routing"
NEW="$HOME/VTC-Research-routing-e005"
BRANCH=codex/industrial-routing-e005
REL=topics/projects/industrial-visual-routing/experiments/E005-divprune-anomaly-routing
# 若从本次 fetch 锁定版本，先设置研究者提供的 E005 目录哈希 EXPECTED_TREE。
# 预先指定 PLAN_SHA 时也可同时校验目录。
git -C "$BASE" worktree list
for t in "$BASE" "$HIST_TREE" "$HOME/VTC-Research-e008" "$NEW"; do
    if test -d "$t"; then
        git -C "$t" status --short --branch
        git -C "$t" rev-parse HEAD
        git -C "$t" diff --stat
        git -C "$t" diff --cached --stat
    fi
done
git -C "$BASE" remote get-url origin  # 核对 Westlife-Engineering/VTC-Research
git -C "$BASE" fetch origin main
if [[ -z "${PLAN_SHA:-}" ]]; then
    : "${EXPECTED_TREE:?need reviewed E005 Git tree ID}"
    PLAN_SHA=$(git -C "$BASE" rev-parse 'origin/main^{commit}')
fi
[[ "$PLAN_SHA" =~ ^[0-9a-f]{40}$ ]]
if [[ -n "${EXPECTED_TREE:-}" ]]; then
    test "$(git -C "$BASE" rev-parse "$PLAN_SHA:$REL")" = "$EXPECTED_TREE"
fi
export PLAN_SHA
printf 'PLAN_SHA=%s\n' "$PLAN_SHA"
git -C "$BASE" merge-base --is-ancestor "$PLAN_SHA" origin/main
git -C "$BASE" cat-file -e "$PLAN_SHA:$REL/PLAN.md"
git -C "$BASE" cat-file -e "$PLAN_SHA:$REL/worker.py"
if ! test -e "$NEW"; then
    git -C "$BASE" worktree add -b "$BRANCH" "$NEW" "$PLAN_SHA"
fi
cd "$NEW"
test "$(git rev-parse HEAD)" = "$PLAN_SHA"
test "$(git branch --show-current)" = "$BRANCH"
git status --short --branch
git check-ignore -q .tmp/e005/scratch
```

若名称冲突先核对既有状态。只在确认是相同任务和来源时续跑，其他情况下使用新名称并同步调整环境路径，不覆盖已有文件。每次准备或重启前记录实时 GPU UUID、进程、显存、磁盘、主存及可用时间。GitHub 不通则等待同步，禁止用直传文件代替。

## 3　预检与阶段顺序

1. 先运行 [INTEGRATION §2](INTEGRATION.md) 的完整 Bash 片段，保留环境和快照。确认 `preflight.json`、`pip-freeze.txt`、SDPA 变体、实际加载路径、脚本 SHA 和单测回执。归档 HEAD、git diff、未跟踪执行脚本和上游补丁。切勿将旧工作树的 Python 缓存和临时文件用作写入路径。
2. 读取[登记说明](../../../../../tools/README.md)，用工具环境在每个逻辑 Run 首次派发前申请 ID，记录主机、命令、快照、父 Run、预算和 attempt。至少分开 smoke、dev、逐库 cal、test 与分析。下方单分片模板由 CLI 展开，不会自动抢占 GPU。各逻辑任务必须有独立输出目录，日志、收据、分片和只读索引分开存。
3. **smoke** 固定 8 正常 + 8 异常，检查 D=576，其余 192，28 层实际长度、原三轴位置、视觉哈希、单 token Yes/No、λ=0 三臂与 V 的贪心序、位置、生成和分数逐一一致。先检查模型在同图处确实读取视觉输入。在独立开发诊断脚本中把 8 对正负图像互换、标签留原位，核查分数随图像迁移、正常信号相应退化，入库前排除输入或评分错接。若小组接近随机，扩到 dev 中固定 32 对复核；仍无信号则降级记录，不按效果选样。此诊断不改正式 worker 和调参矩阵。
4. **dev** 只用 KSDD2 的 631 张，执行完整 21 个配置。固定输入/库，选值由 [choose](protocol.py) 自动完成。列出全网格得分与选中理由。保存 freeze.json 的 SHA-256 并封存。不得依据其他库结果重选；权重退化为 0 也是结果。
5. **cal → test** 每个库独立推进，优先 VisA。按[评分程序](evaluate.py)生成 cuts.json。对每库 D/V 各核前 8 个同 ID 的旧 SDPA 校准行，先验差异后继续，旧行不入表。按类别检查 cal 数量、同分、超阈值比例、A_max 独立阈值、normal_scale 及 DY 与 V/AN 的重合度。确认本库阈值封存后才允许本库 test。逐图测试顺序由代码重建；测试后同样核对原 D/V，保存差异原因、样例、旧来源和新运行定位。历史回归先比同图和逐产品，再用 macro_recall、macro_fpr 和 auroc 核对 E004。

### 命令模板

下列仅示范单卡顺序验证与阶段衔接，动态调度时各阶段仍使用相同参数。执行前设置空闲 GPU 编号，继承环境预检片段导出的变量。每次调用 GPU 前再核对占用。本例用已有工具 Python；若工具环境入口变化，使用满足 tools/requirements.txt 的独立环境。将实际 Run ID 和命令追加到私有 ledger，不用截断重写。

```bash
export TP="$E005_HISTORY/tools/bin/python"
: "${GPU:?set one verified idle GPU}"
new_run_dir() {
    local id
    id=$("$TP" -B tools/register_run.py --new-id --host gpu41) || return 1
    mkdir "$R/$id" || return 1
    printf '%s\n' "$R/$id"
}
stage_one() {
    local phase=$1 dataset=$2 out=$3
    shift 3
    mkdir "$out/shards"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" -B "$E5/worker.py" \
        --phase "$phase" --dataset "$dataset" --part 0 --parts 1 \
        --out "$out/shards/000.jsonl.gz" "$@" > "$out/worker.log" 2>&1
    CUDA_VISIBLE_DEVICES='' "$PY" -B "$E5/evaluate.py" \
        --phase "$phase" --dataset "$dataset" --folder "$out/shards" \
        --out "$out/result.json" "$@"
}
SMOKE=$(new_run_dir)
stage_one smoke KSDD2 "$SMOKE"
# 先完成上文 smoke 的工程验收和错图检查
DEV=$(new_run_dir)
stage_one dev KSDD2 "$DEV"
F="$DEV/result.json"
sha256sum "$F"
# 确认开发冻结后分库执行。以下用 VisA 举例，另两库分别替换 DS
DS=VisA
CAL=$(new_run_dir)
stage_one cal "$DS" "$CAL" --freeze "$F"
CUTS="$CAL/result.json"
sha256sum "$CUTS"
# 先完成校准检查和历史 D/V 抽核
TEST=$(new_run_dir)
stage_one test "$DS" "$TEST" --freeze "$F" --cuts "$CUTS"
ANALYSIS=$(new_run_dir)
CUDA_VISIBLE_DEVICES='' "$PY" -B "$E5/intervals.py" --dataset "$DS" \
    --freeze "$F" --cal-folder "$CAL/shards" --test-folder "$TEST/shards" \
    --cuts "$CUTS" --out "$ANALYSIS/intervals.json"
```

这里的 result.json 在 dev 承担 freeze、在 cal 承担 cuts。其余阶段不得把示例文件名当作固定路径。每个阶段的验证必须成功，调度器检查退出码，不能把 Bash 注释当作自动门禁。若任务中断，根据记录恢复原变量，不从头新建全部 Run。

## 4　并行、恢复与止损

- CLI 根据现场用 Bash 或 Python 组织后台队列。每个进程仅见一张实时空闲卡，B1 全模型，按图像组拆分，同图所有方法同进程。建议 smoke 单片，dev 8 片，各库 cal/test 分别 8 或 16 片。一次锁定每阶段每库的 parts，part 从 0 到 parts−1，组哈希取模；并发数可减少。每片独立日志、清单与 GPU UUID。若建库成本高，先减少分片或按精确哈希复用同类库，未经逐张核验不要替换建库路径。
- 验收同一逻辑阶段时，把选定成功尝试的每片及其同名 .done.json 放在一个干净的本机目录（可用只读链接）。整阶段只调用一次 evaluate.py。程序拒绝漏片、重片、换库、样本错序、错误的臂或参数、重复行、标签/输入错配和非有限分数。每次重试换 attempt 目录，旧日志、失败分片、.partial 留证。分片冻结配置、快照、环境和输入均一致才可复用；修改核心代码使旧 freeze 失效时须重建受影响阶段，禁止改哈希强行通过。
- 调度器监控进度、进程返回码、磁盘、单卡峰值与累计 GPU·h，空卡释放后继续派发。75% 预警并重估，90% 保留核验和报告余量，预测无法在余额内收尾时不再启动长分片。重试只限实现修复与同协议恢复。同一错误重复出现先查明原因，不盲目循环。OOM 先退出本次失败进程、找可用卡、缩小内部检索分块并核对原始索引等价性。仍不行则隔离该项，不降精度、不缩输入。单库失败可继续其他已具备前置条件的库。不要操作他人进程或删除旧资产。
- 允许自行适配依赖路径、日志记录、分片、临时空间和统计展示。需要新增训练、扩大数据或预算、改变评分与 λ 规则、改动历史文件时，停止相关工作并说明。CLI 持续检查后台任务直到可验证完成或具体阻塞，最终汇报已耗资源和可恢复位置。

## 5　验收和并入 main

1. [主评分器](evaluate.py)产出样本核验、开发曲线、阈值、宏 AUROC、召回与误报、同 5% FPR 描述值、覆盖及双向计数；[独立重采样](intervals.py)给出召回和误报等差值区间，宏 AUROC 仅点估计。核对两实现共有的点估计，误差大于 1e−10 先复查。检查 diagnostics（均值与分母）中的同权 Jaccard、顺序发生变化的图占比、仅对变化图统计的首次分歧步、自然回答与覆盖。按 PLAN §4 交付 A_max 图像分数与定位 AUROC、三档前缀覆盖、分歧分布和 fpr_gate。若组内无有效样本，报告 NA 和分母。metrics 另含强纹理正常件误报数。CLI 负责错图检查、逐类案例、资源记录和结果汇总。原始分数按未舍入值重建报警，抽查逐图原始记录，复核主结论方向。结果有利与不利都保留。
2. **服务器先整理**。可合入 main 的内容包括 E005 最终代码和测试、解析后的小型配置、无逐图原文的汇总 CSV、置信区间、必要图表、REPORT.md、REVIEW.md 纠错链、results/runs 单条记录、证据 URI/哈希、索引及项目状态。每项结果能追到数据、分片、配置、命令、环境和父 Run。按[复现规范](../../../../../protocols/reproducibility.md)登记失败与不完整项。禁止提交 .tmp、旧资产链接、模型、特征库、原始样本和预测、日志、私有截图或密钥。同盘哈希不作异地备份。
3. **交付顺序**。在新 worktree 内先核对 status、diff、未跟踪文件，重建索引并验证。用户明确授权本次提交和推送后，选择性暂存清单内文件，核查 staged diff，推独立分支，在 GitHub 审核合入 main。合并前如有并行 Run 冲突，保留双方原件，按来源重建生成表。Windows 再从 GitHub 拉取并验证 SHA，之后再写导读或重画图。未获授权时只报告待提交文件与服务器路径。保留工作树和私有证据，另行决定归档，不自动移除。
