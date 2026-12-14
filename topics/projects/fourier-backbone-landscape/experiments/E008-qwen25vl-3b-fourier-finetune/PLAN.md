# E008 · Qwen2.5-VL-3B 全参 Fourier 指令续训

## 科学协议

问题是从同一个 vanilla checkpoint、在完整通用单图指令数据上继续训练后，本地 2/3 能否达到发布的 Fourier 权重的同协议质量，以及同一配方在两个新预算的效果。官方 600K 行清单、训练代码和若干超参数未公开。E008 可以校准黑盒任务表现和实现，无法逐条证明恢复了作者的训练轨迹。原文数值和版本差异见 [SOURCES.md](SOURCES.md)，全量替代集见 [DATA.md](DATA.md)。

|阶段|每个空间轴保留|名义 token 留存|起点|放行条件|
|---|---:|---:|---|---|
|1|2/3（权重标签 0.67）|44.44%|vanilla 66285546d2b8|先完成系统验收与正式训练授权|
|2|3/4|56.25%|同一 vanilla|阶段 1 全量评测通过并经研究者确认|
|2|1/2|25.00%|同一 vanilla|同上|

每档独立训练。原生 merger 接 DCT2、低频矩形裁剪和 iDCT2。在每图 merger 网格分别向下取整并至少留一格，评测记录原始 / 实际 token 分布。严禁在低预算臂改变分辨率、去掉困难数据、冻结模块或改用 LoRA。三臂同一版通用指令清单，同一 shuffle seed；工业套件只在最终冻结权重后的评测进程可见。

**论文配方（primary-paper）**　2 epochs、表列 batch size 128（本地解释为 global batch）、全 ViT / merger / LLM；AdamW，ViT/LLM 峰值 LR 1e-6，merger 1e-5，cosine、warmup 0.03。像素范围 200704–1806336。**本地选定（workspace-inference）**　W0 共用 processor 和模板，assistant 内容与结束标记参与 next-token loss，右 padding，禁静默截断，最大位置 128000，所有行先做长度验收。Seed 42、weight decay 0、betas (0.9,0.999)、eps 1e-8、grad clip 1.0、SDPA、gradient checkpointing；微批与累积步按硬件预筛成对锁定。默认 GPU 优化器 AdamW，offload 配置用 DeepSpeedCPUAdam。精度是待验证的系统因素。训练一次完整 epoch 遍历所有验收行；不整除的 epoch 补零监督虚拟行，与真实行一起 shuffle，保持各 rank 调用和累积边界一致；验收虚拟行不贡献梯度、optimizer 更新数及调度，FP16 overflow 跳步须计数。实际计划更新数是每 epoch 向上取整 N/128、共两次，600000 行为 9376 次。每档留存输入清单和实际样本计数。

## 并行及迁移

|候选|设备与梯度累积（每卡 microbatch 1）|用途|
|---|---|---|
|A|10 × 12 = 120；10 × 16 = 160|ZeRO-3 无 offload 或 optimizer offload，两种 batch 偏离 128，不能直接锁作正式配方|
|B|5 × 24 = 120；另一 PIX 组作为第二任务需独立验收|测 CPUAdam、内存和同机竞争。不能用单组结果推断双组吞吐，阶段 1 通过前禁止并跑新预算|
|C|8 × 16 = 128|ZeRO-3 ± optimizer offload，满足样本批量，余卡保留给校验；正式选择以实测表为准|
|gpu41|8 × RTX 3090，8 × 4 × 4 = 128，BF16 + SDPA + ZeRO-3|真实数据有界短跑通过，纯 GPU AdamW，正式 0.67 待批准|

设备裁决及对应命令、分项失败、更新时间和换算见 [FEASIBILITY-SMOKE.md](FEASIBILITY-SMOKE.md)。正式训练授权尚待目标机、卡数、占盘、墙钟与卡时上限、断点保留和执行范围。gpu41 已核验两套模型、BF16、全量数据以及完整 3B 保存、恢复和导出加载。8 卡候选为微批 4、累积 4、workers 4、50M 子组及 50M 通信桶，真实数据五步中记录四步非零更新。正式 0.67 仍待四库重叠审计补齐与研究者授权。

**gpu39 预筛决策（local-measurement；跨全量为 estimate）。** 实测支持继续验证 8 卡 FP16 + SDPA、ZeRO-3 optimizer CPU offload、每卡微批 2 × 累积 8。与微批 1 × 累积 16 做同一批样本的逐步配对，两对实际非零更新合计耗时 575.9→414.3 s、板卡能耗 150.17→117.37 Wh，有效吞吐提高 39.0%。在 600000 行参考情形，按微批 2 有效步中位数 207.1 s 粗估单档两轮 22.5 天、4316 GPU·h。若真实单图清单接近 779289 行，按同一夹具速率约 29.2 天。默认 8 卡与 10 卡 GPU AdamW 均首步 OOM；8 卡缩小为 50M 子组也在下一步反传申请 594 MiB 失败。微批 1 + CPUAdam 作显存或数值诊断对照。在训练数据验收、真实长尾、至少 5 个有效更新、正式可恢复断点及容量解决前，gpu39 正式启动为 No-Go。gpu41 八卡原生 BF16 是另一路独立候选，其速度和显存需现场测定。主机间不按型号推算加速比；若 gpu39 完整数据不满足可承受墙钟、再次发生 FP16 持续溢出或无法满足长尾显存，保持所有 E008 科学参数迁移至 gpu41，再据同一批数据选择最快通过方案。详细时长、能耗与失败位置见[实测表](FEASIBILITY-SMOKE.md)。

## 未来正式命令（unverified）

在本目录、目标机已验收的训练环境运行。磁盘规划见 DATA，独立 run 根位于已核验的大容量卷。将只读数据放入训练进程白名单。正式训练前核对 acceptance、模型与代码的哈希，确认全数据 PIL、全 manifest 分词、split 隔离和机器短跑。严禁对预筛样本运行 train 模式。

```bash
set -euo pipefail
if [[ $(hostname -s) == gpu41 ]]; then
  source "$HOME/vtc-envs/e008-train/env.sh"
fi
export MODEL_DIR="$HOME/vtc-assets/models-by-rev/Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b8"
DATA_ROOT="$HOME/vtc-assets/training/e008/next"
python prepare_data.py stage-primary --data-root "$DATA_ROOT" --workers 8
export IMAGE_ROOT="$DATA_ROOT/images" MANIFEST="$DATA_ROOT/train.jsonl"
for ratio in 2/3 0.75 0.5; do
  python train.py --preflight --model-dir "$MODEL_DIR" --train-manifest "$MANIFEST" \
    --image-root "$IMAGE_ROOT" --max-seq-length 128000 --ratio "$ratio"
done
export CUDA_VISIBLE_DEVICES="${IDLE_EIGHT:?填入现场复核的八张空闲卡}" GLOBAL_BATCH=128
# 在经过新授权的目标机选择对应的实测/待测路径
case "$(hostname -s)" in
  gpu39) export PRECISION=fp16 MICRO_BATCH=2; opt=cpu ;;
  gpu41)
    export PRECISION=bf16 MICRO_BATCH=4 WORKERS=4 ZERO_SUBGROUP=50000000
    export DS_OVERLAP_COMM=1 DS_REDUCE_BUCKET=50000000 DS_PREFETCH_BUCKET=50000000
    export DS_MAX_LIVE_PARAMS=200000000 DS_MAX_REUSE_DIST=200000000
    opt=none
    ;;
  *) exit 2 ;;
esac
R="$HOME/vtc-runs/E008/official-calibration"
mkdir -p "$R"
export EVAL_DATA="${EVAL_DATA:?四个已核验的通用校准 split 挂载}"
python audit_overlap.py "$MANIFEST" "$IMAGE_ROOT" "$EVAL_DATA" "$R/overlap.json"
STEPS=8 bash run.sh smoke 2/3 "$opt" "$R/short"
```

检查短跑逐 rank 记录，核准预算、数据交集和吞吐后，另起正式作业（示例接续上段 shell 环境）。

```bash
bash run.sh train 2/3 "$opt" "$R/r067"
# 已核验完整 ZeRO checkpoint、相同配置及科学资产，独立的新 attempt 目录
# RESUME="$R/r067/checkpoint-500" bash run.sh train 2/3 "$opt" "$R/resume-r067"
```

训练结束由入口汇聚完整模型与 processor 至本次输出的 export/。分别核对分片和索引、词表、配置与 config.json.fourier_compression、实际 token、导出与 ZeRO checkpoint 的张量/输出等价，再运行三臂全量校准。验收通过且授权后执行以下命令。

```bash
export CUDA_VISIBLE_DEVICES="${IDLE_EIGHT:?重新核对八卡}"
export CALIBRATION_RECEIPT="$R/quality/calibration.json"
bash run.sh train 0.75 "$opt" "$R/r075"
bash run.sh train 0.5 "$opt" "$R/r050"
```

## 质量校准和交付评测

0.67 完成后，在同一 BF16 目标环境、同一官方 Fourier 推理补丁、按臂独立进程，对 W0 vanilla、W1 发布的 0.67、本地 0.67 新导出完整跑四库。W0 走 dense；W1/本地 0.67 均显式 ratio=2/3。共同使用 W0 processor、SDPA、batch 1、200704–1806336、greedy、beam 1、相同任务配置和停止条件，记录每臂实际生成参数。复用 E001 固定历史 Chat 路径和评测提交 9a895c4424b71c65745cf260c6a6b25b25c3e428。复跑当前两个控制臂；历史分数只供排障。每张表记录逐样本 ID / 标签 / 原输入像素哈希、预测、视觉槽数、原始分与按源图配对不确定性。对可二值化指标列出错→对和对→错。工业图在正式训练环境之外。

|基准|冻结范围与指标|计划输出|
|---|---|---|
|OCRBench|E001 test 1000，原生题型匹配，正确总数及百分比|W0、W1、本地三档，同原始图|
|DocVQA|E001 validation 5349，所有参考答案取最优 ANLS|四库均审计训练源图或内容哈希与评测交集|
|TextVQA|validation 5000，无外部 OCR，EvalAI soft accuracy|逐题软分|
|MME|test 2374，每图双问，分别列 perception/cognition 和相加原分|完整成对评分|
|MVTec-AD、VisA|评测阶段冻结发布版与正常/缺陷 test 图；固定类别提示和异常分数定义；图像级 AUROC，分品类与宏均值|五臂同清单、阈值/解析规则预注册|
|TRODO|预选 Mendeley v1，完整里程表图读数。冻结逐图转录与小数点，整串准确率、字符错误率，机械/数字分别报告|正式确认源文件、划分、预处理与评分器后冻结同一份 manifest；暂未评分|

工业横评拟使用每臂相同的完整测试图片、原始像素、Qwen 模板和像素上下限（workspace-inference）。MVTec-AD 用官方 test，VisA 用固定 1-class 设定的 test。两者对同一类别模板询问是否存在缺陷，greedy 首回答位置按候选 Yes/No 的对数似然差排序；冻结两条候选的实际 tokenization，多 token 时用 teacher-forced 整串 log probability，并报告分品类 AUROC。TRODO 用原图、统一数字转录提示、相同输出解析器，保留小数点与前导零；先验收正式标注对这些字符的有效性，公布不可判定图数与分母。每项固定数据文件和样本 ID、标注规则、提示、评分脚本 SHA；按原图分组做配对计算。工业数据与评分器均未在 E008 预筛中读取。TRODO 的版本和标注边界见[已有文献核查](../../../../surveys/block-local-freq-spatial-vtc/literature/03-QWEN-BLOCK-INTERFACE-AND-INDUSTRIAL-DATA.md)。

本地预注册的放行阈值（workspace-inference，待审查者在看成绩前确认）：以 W1 为参照，各库均须通过；OCRBench、DocVQA、TextVQA 按 0–100 表示，配对差值的单侧 95% 下限 ≥ −1.0 分；MME 总分下限 ≥ −40 原分。固定 seed 42，按共享源图分组有放回抽样 10000 次，MME 在类别内重采样成对题并按原生聚合重算。若有效样本不足、输入未配对、置信下限未达或重叠核查失败，停止扩展，复核数据/精度/补丁/导出及 scorer。逐项列本地−W1 与本地−W0；相近均分无法证明作者原始 600K 已复原。

正式训练前运行 [audit_overlap.py](audit_overlap.py) 生成精确 RGB 交集、样本 ID 与分母；人工按图源命名空间补核改码、重裁与别名。按通用训练源图 ID 和解码为 RGB 后的尺寸/内容哈希与四个校准 split 对账。相同训练图若出现在评测，不删除正式训练行；记录命中数、分母、图源，并在查看得分前冻结无交集的评测子集作为额外敏感性分析。完整公开 split 成绩照常报告，有重叠或无法核验时暂停把成绩解释为 held-out 并暂停扩展。

**导出验收与四库校准命令（unverified）**　在目标机上准备 E001 的离线 mounts 和固定 lmms-eval checkout，按 [MME/TextVQA 版本](../E001-qwen-fourier-reproduction/config.json) 和 [实际分片校验流程](../E001-qwen-fourier-reproduction/stage_data.py) 逐文件核对大小与 SHA，检查 [E001 数据锁](../E001-qwen-fourier-reproduction/assets.json) 与 [OCR/DocVQA 分片哈希](../E001-qwen-fourier-reproduction/s2a-assets.json)。指标脚本用每臂 trace 的像素张量哈希映射实际送入模型的图；MME 用原始类别与成对图号，TextVQA 按源 image_id、DocVQA 按文档与页号、OCRBench 按原始图像字节哈希分组。evaluation_inputs.py 检查 14 个分片并按原始行序保存源图组。核对 scorer SHA、generation 参数、全部样本数及逐题配对，再判定置信界。

```bash
set -euo pipefail
python check_assets.py fourier_code
python verify_training.py export --base "$MODEL_DIR" --export "$R/r067/export" \
  --ratio 2/3 --precision "$PRECISION" --require-update --generate --device cuda
export LMMS_SRC="${LMMS_SRC:?已固定提交的评测 checkout}"
export EVAL_DATA="${EVAL_DATA:?E001 协议的四个本地数据挂载}"
export CUDA_VISIBLE_DEVICES="${IDLE_EVAL_GPU:?一张空闲 BF16 卡}"
ref="$HOME/vtc-assets/models-by-rev/whyisverysmart/Fourier-Qwen2.5-VL-3B-0.67@efa34af7f4a8"
for task in ocrbench docvqa_val textvqa_val mme; do
  bash evaluate.sh vanilla "$MODEL_DIR" "$task" "$R/quality/vanilla/$task"
  bash evaluate.sh official "$ref" "$task" "$R/quality/official/$task"
  bash evaluate.sh r067 "$R/r067/export" "$task" "$R/quality/r067/$task"
done
python calibrate.py "$R/quality" --manifest "$MANIFEST" --overlap "$R/overlap.json"
```

通过后用同一 evaluate.sh 分别传 r075 和 r050 对应的导出。评测五臂之外，另行需要分离压缩与额外训练的因果效应时，须从同一 W0 完成 matched-data dense 续训；本实验三臂校准不包含该成本。

## 在相同质量协议内选最快配置

先固定完整数据、像素上下限、两轮、初始化、全参、global batch=128、LR/调度和目标 token 归一化。用相同 seed、source row ID 集合及目标数比较八卡 microbatch 1 × 累积 16 和 microbatch 2 × 累积 8；较高 microbatch 可能减少每更新的参数通信，拼入一个 batch 的图像 patch 也会提高显存峰值。核对对应步 loss、grad norm、overflow、三个模块的实际更新和最坏输入。最终以 0.67 四库门禁确认质量。按通过者的有效样本/秒、目标 token/秒和同步 sec/update 选择速度最快者，GPU Wh/有效更新、Wh/样本和峰值温度为辅助指标。名义 batch=120/160 的结果只进入工程诊断。

启动脚本在短跑按约 1 秒间隔，正式长跑按约 15 秒间隔对实际使用的卡记录 timestamp、UUID、功耗/功率上限、GPU/显存利用率、显存、核心/显存时钟、温度、风扇、P-state、PCIe 代际/宽度与 throttle bitmask 到各 Run 的 gpu-telemetry.csv。同一入口并行保存板卡 NVML 累计能量、PCIe RX/TX、主机 CPU 利用率与可用内存至 pcie-host.jsonl。用 rank 同步边界读取完整有效更新窗口，积分各卡板功耗；CPUAdam 的 CPU 和 DRAM 未计入 GPU 电量。gpu39 RAPL energy_uj 在本账户下不可读。质量比较不改变功率上限或时钟。在真实训练长度分布上补测稳态中位数/长尾、初始化与存盘摊销，再锁长期调度。

```bash
python gpu_metrics.py "$R/short" > "$R/short/gpu-summary.json"
# 在下一轮经授权的独立短跑比较另一微批，保持 CPU/GPU optimizer 位置与正式环境一致。
if [[ "$MICRO_BATCH" == 2 ]]; then alt=1; else alt=2; fi
MICRO_BATCH="$alt" STEPS=8 bash run.sh smoke 2/3 "$opt" "$R/short-alt"
python gpu_metrics.py "$R/short-alt" > "$R/short-alt/gpu-summary.json"
```
