# E006 复验入口

## 1　从轻量记录开始

在仓库根目录用 Python 3.10 或以上运行以下检查。只需标准库，无需模型、图像或 GPU。gpu41 上 `/usr/bin/python3` 是 3.8.10，请用下方版本或 `~/vtc-envs/block-local-official/s2prune/bin/python`。

~~~bash
E=topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression
python3.10 -B "$E/audit_public6.py"
~~~

[公开核查脚本](audit_public6.py)以 [执行清单](results/execution.json) 为起点，比对锁定的源文件、发布时全部脚本和表图摘要，逐项核对 64 个配置在 3 个数据集上的分母、检出、误报、宏 AUROC 和 AP。它还会检查 E005 同名字段、双向转移、筛查、逐产品剔除、曲线取值与相邻关系、代表配置与新对照的比较范围，以及分卡、分阶段和按 Run 三种资源汇总。未持有下节的原始证据时，复核范围止于已发布的表和记录之间是否一致。清单自身没有外部数字签名。

## 2　从逐图证据复验

在 gpu41 原执行树打开一个独立 shell。下列操作不启动模型推理。执行时的原始入口要求 HEAD 等于计划提交 `1abc5c96142d351597480445ed64cf8f4562d4c9`。提交结果之后请使用下文的[归档复验入口](verification/archived.py)。它核实实际 HEAD 的计划祖先、原始根树、四个设计文件、归档执行记录与源文件，进程内只替换工作树版本的鉴定函数，沿用逐图和全部数值核查。保有本次实现、原始路径和未变更的依赖即可，无需切换分支。

~~~bash
cd ~/VTC-Research-routing-E006
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
"$PY" -B "$E6/verification/archived.py" check
"$PY" -B "$E6/verification/archived.py" history
"$PY" -B -m unittest discover -s "$E6" -p 'test_*.py' -v
~~~

`runtime.sh` 清空进程的可见 GPU，指向 E006 私有输出 `$R=.tmp/e006`、只读 E005 原件 `$H5=~/VTC-Research-routing-E005/.tmp/e005` 和前期图像清单、解释器及字体所在的 `~/VTC-Research-routing/.tmp/ivr`。`$SNAP` 指向本轮的 SDPA 副本。`checks6.py check` 对照冻结协议与模型、输入、代码摘要，`history` 再核验 E005 全部证据文件、环境清单和上游版本。

完整复验用两个后台窗口分别执行，前一个结束后再开下一个。日志只能放在未纳入签收的 `$R/verification` 或其他独立临时目录。命令中的窗口名与输出名含唯一时间。终端退出后可按 `.rc` 是否为 0 和日志末行的 `E006 PASS` 判断是否完成。

~~~bash
e006_check_in_background() {
    local action="$1" id file
    case "$action" in
        verify|rebuild) ;;
        *) return 2 ;;
    esac
    id="e006-$action-$(date +%s%N)"
    file="$R/verification/$id"
    tmux new-session -d -s "$id" \
        "source '$E6/runtime.sh'; set +e; '$PY' -B -u '$E6/verification/archived.py' '$action' > '$file.log' 2>&1; echo \$? > '$file.rc'"
    printf '%s\n' "$file"
}
e006_check_in_background verify
# 上一项完成后执行
# e006_check_in_background rebuild
~~~

- `verify` 先核对原始产物集合、文件大小和 SHA-256，包括失败尝试、调度日志、输入与旧证据索引、源代码快照和分数矩阵。核对有效分片的父记录、校准封存顺序及注册行，按已验收的分表重建汇总并比较。
- `rebuild` 再逐图读取被选中的原始记录，检查模型入口、分数读出、正常库、回放与分组，独立重建阈值、2,000 次配对重抽、机制表、资源拆分及 SVG。只接受逐字节相同的结果。这里没有第二轮模型推理。
- [额外的外部库核对](crosscheck6.py)从已验收的分数矩阵独立排序重定阈值，调用隔离环境的 scikit-learn 1.5.2 分别计算每个产品的 AUROC、AP，核对逐产品和各库汇总值。阈值、同分与检出误报须精确一致，两项浮点指标容差 10⁻¹²。该核对共享输入矩阵，不检验模型推理。
- 若只查一例，`case6.py` 从 [样本索引](results/mechanisms/cases.csv) 取该库首条记录，或接受至少八位、在该库测试集内唯一定位一张图的 `case_sha256` 前缀。同一张图可以出现在多行事件中，如下例的 `7c0afa32eeb8`。每类事件按冻结顺序只举第一例，分母见 `population`，总体判断依据全量转移表。

~~~bash
PYTHONPATH="$R/expert/isolated:$PYTHONPATH" "$PY" -B "$E6/verification/archived.py" crosscheck
"$PY" -B "$E6/verification/archived.py" case --dataset VisA
"$PY" -B "$E6/verification/archived.py" case --dataset VisA --case 7c0afa32eeb8 --arms ST D1_neighbors_10 --indices
"$PY" -B "$E6/verification/archived.py" case --dataset VisA --arms D ST AN AP192 PC_MAP_1 DINO192 --indices
~~~

## 3　执行链与恢复边界

本节用于追踪已执行的命令。复验不需要再次建库、下载、重排队或写入原运行目录。原地重复初始化会触发防覆盖保护。实际命令、父记录和状态按 [Run 索引](results/run_index.csv) 的 `run_id` 在 `results/runs/<run_id>.json` 查询。每条记录的 `evidence_index_uri` 给出逐文件清单。URI 中的 `gpu41` 是物理宿主名。

| 阶段 | 命令或实现 | 证据位置和约束 |
|---|---|---|
| 环境与旧证据 | `bash prepare.sh`，`history6.py`，`inputs6.py` | `$R/preflight`、`$SNAP`、`$R/checks`。只在 E006 输出端适配旧预检的路径保护。`upstream.head`、`upstream.diff`、`pip-freeze.txt` 与旧运行逐字节比对 |
| 外部检测 | 见 [EXPERTS.md](EXPERTS.md) 和 [资产锁](experts/assets.json)。`industrial6.py smoke` 验收先导输出，`industrial6.py pretest --workers 8` 执行开发与正常校准 | `$R/expert` 内隔离依赖、正常库和权重。每个 CPU 子进程使用四线程。直接图级分数与热图选序分别交接，三路热图的语言读出在 GPU 阶段进行 |
| 固定协议 | `checks6.py tests` 和 `checks6.py freeze` | `$R/manifest/science.json`、`$R/code/<stamp>`。由 `contract6.FILES` 锁定模型路径、选择器、推理和统计代码。`layouts6.py` 仅查看正常参考图，组别在 GPU 启动前固定 |
| 逐卡调度 | `fleet6.py watch`、`pipeline6.py follow --arm` 分处 tmux 窗口 | 定时记录 `nvidia-smi`、UUID 和 PID。实际空闲、分片就绪后逐卡复查绑定，每进程一卡。仅在本轮进程存活期间计费，装载、交接、失败和退出均包含。`progress6.py` 汇报队列、当前任务、累计 GPU·h、磁盘及心跳 |
| 交接 | `pipeline6.py` 按 [stage6.py](stage6.py) 的依赖调度 | KSDD2 首库允许提前进入旧方法回放。16 张小试逐图核查后计入开发集一次。校准和测试先各自回放每产品头两张。测试输入检查、外部推理和 Qwen 测试均须等该库 64 项阈值封存 |
| 评分 | `analysis6.py VisA`，然后 `analysis6.py MVTec` 和 `analysis6.py KSDD2` | 三库均独立评分。后两库沿用主库的代表项与通过项列表安排附加配对，不在迁移集重新筛选。`$R/runs/<run_id>/attempt-*/` 留全对区间、逐步扣分、阈值扰动和专家分片明细 |
| 汇总 | `close6.py synthesize` | GPU 工作进程与监控退出后，合并表格和图、资源账、清单与 Run。完整实现差异见执行清单的 `implementation_patch`，原始证据与权重保留在服务器 |

每个 GPU 作业的 `task.json` 绑定配置、分片、产品和输入摘要。逐图文件经原子发布并带独立摘要。失败时暂停发新任务，保留 `$R/fleet/failed`、`$R/fleet/slots/<slot>/lane.log` 和 `$R/runs/<run_id>/jobs/<key>/attempt-*/`。排查后仅在本轮授权仍有效、恢复相同任务时用 `fleet6.py retry <key.json>`，确认问题消除后将 `$R/fleet/control/pause` 另存。只恢复同指纹、同输入且完整的行。完成分片以 `$R/fleet/completed` 及各 Run 的 `accepted.json` 联合指认。重试的额外占时全计入资源账。已验收的运行目录保持不变。
