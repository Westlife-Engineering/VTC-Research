# E009 MMAD 七任务复验

[原三任务与模型协议](README.md) · [本轮配置](extended.json) · [三任务验收基线](https://github.com/Westlife-Engineering/VTC-Research/tree/73fa464086e9fc39dd3840fea65d7f3b61ecf51c) · [七任务报告](../MMAD7-REPORT.md)

本轮在 gpu41 从三任务已验收的原始作答出发。原题编号、选项、参考图、生成、模型与算子均沿用基线。配置中的 root 指向新增运行。原三任务推理、原独立官方重评分与早先单图实验分别由 resolved.json、official.json 和上级 resolved.json 定位。原始证据只读。下列命令展示执行顺序，在本目录执行。独立复验须在新的工作副本中分配独立运行目录，用新 ID 和实际开始时间替换本轮的绑定，在生成扩展配置前将副本里的 extended.json 移到临时目录。不要对已验收目录重新执行写入命令。

## 题单和执行

- [extend.py](extend.py) 先验三任务 accepted.json 和预测的 SHA-256、原 E001 全量清单、原标注及图像内容，再取差集。原始 Object Structure、Object Details 和 Object Analysis 共 3,052、3,024、3,084 题，按官方归为一项，保留原始类型至官方汇总。八张预检图分别取四来源中第一张具备两项物体题的正常图和第一张具备两项新增缺陷题的异常图。推理入口 [engine.py](engine.py) 与基线逐字节一致。
- 使用 [diagnostic.py](diagnostic.py) 观察 Fourier 官方 DCT。保存参考、待检的总能量保留率、去 DC 保留率、24² 重建残差和全局 RMS。每张图只在首个新增问题的 C-F 记录中存一份，按图查找。无掩码进入推理。O-F 参考不经过 DCT，参考频谱仅作为 C-F 的诊断。比较时逐题检查同图在同一路径下的输入哈希、视觉输出哈希及选点一致。
- 两次诊断预检分别因 Python 导入同名函数和漏数独立官方裁剪对照而中止。改为显式导入模块，按两幅图各三次和独立重算五次核对。正式请求固定只观察两次。诊断开启前后的输出逐字段比较，排除运行进程标识、耗时和新增诊断。失败日志和当时的源码保存在 smoke-dct-failed、smoke-dct-failed-2 及同级日志。首次无诊断预检记录保存在 pre-dct、smoke-all，正式推理快照见 formal-source，收尾源码见 final-source。
- 每卡一个进程，按 12 张查询图抢占连续分块。两组各自按序领取，完成块原子改名。仅对空闲卡切换模型组。中断时先确认没有本次 worker 在写，再在原配置和期限内重启 launch7.sh。重新领取时跳过已完成块。长任务的截止时间按本轮最早检查时间算，已预留退出时间。

```bash
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
A=$HOME/VTC-Research-routing/.tmp/ivr/analysis/bin/python
N=$HOME/vtc-runs/fourier-industrial-ad/E009/mmad/20261222T130626Z-gpu41-47d3a57a774f4f99a06beb5670b923e9
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
(cd .. && "$P" -c 'import inputs; inputs.assets(inputs.json.load(open("resolved.json")))')
"$P" extend.py "$N"
bash evaluate.sh check
"$P" -m unittest -v test_extend
"$A" -m unittest -v test_seven
export E009_MMAD_CFG=extended.json
# 无旁路的预检来自本次 source/，下方是用最终源码重建对照的方式
# 无 combined_counts 的控制副本走原三任务的 Host.run_image，清单仍然只含新增题
"$P" -c 'import json; cfg=json.load(open("extended.json")); cfg.pop("combined_counts"); print(json.dumps(cfg))' > "$N/control.json"
E009_MMAD_CFG="$N/control.json" "$P" run.py smoke --devices 0 1 --fourier 1 --suffix smoke-all
"$P" run.py smoke --devices 0 --fourier 1 --suffix smoke-dct
"$P" diagnostic.py "$N"
"$P" verify.py --smoke smoke-dct smoke-all
"$P" estimate.py
bash launch7.sh --devices 0 1 2 3 4 5 6 7 --fourier 2
"$P" monitor.py
unset E009_MMAD_CFG
"$A" masks.py
bash score7.sh
E009_MMAD_CFG=extended.json "$P" record7.py
```

## 离线验收

[score7.sh](score7.sh) 依次执行新分片验收、[原序合并](seven.py)、分层重抽、token 反解与独立计数、[官方评分](official.py)、[关联分析](association.py)和[绘图](figures7.py)。官方评分使用原 score-only 运行校验过的 seaborn wheel 与 tqdm，加载原版发布代码。按原始答案字母判分，使用无模糊回退守卫核对官方解析。旧题和新题逐行保留原 run_id，合并前后都按 SHA-256 核验。分析环境单独记录，随机种子 42，分层键为来源、产品、路径状态。原三项点估计须与历史表一致，重抽簇从 8,326 增至 8,366，区间允许随重抽序列变化。严格单字母列仅用于检查格式。

- [masks.py](masks.py) 重新核验发布压缩包，按相同产品、缺陷路径和图号读取 DS-MVTec 的 mask、VisA 与 GoodsAD 的 ground_truth、LOCO 同名目录全部 PNG 的非零像素并集。以原图像素与原 24×24 格有正面积交集为准。首轮几何检查遇到全幅逻辑标注，mask.log 保留拦截记录，复核后单独标记 full_grid。保留所有题，仅在空间统计中排除全幅掩码。
- 逐图几何和标注 SHA-256 在 masks.jsonl。combined/ 下的 features.csv、alternate_mask.csv、correct.csv 与 predictions/ 保存在服务器。旧版诊断仅按相同图像字节、产品和标签核对，不引入旧版预测。空间关联按异常图×任务统计，同图在同一缺陷任务至多一道题。对包含多个物体分析题的查询，频域关联先取每图每任务答对比例，每图一票。原官方分数不受此处理影响。
- 只重绘图件时使用 `"$A" figures7.py`。各来源、配对、双向变化和诊断 CSV 在 [结果目录](../results/mmad7/)。注册记录使用工作树根目录的 tools/register_run.py，参数为 --topic fourier-backbone-landscape --experiment E009 --record 和本轮 registration.json，再生成索引并核验。

## 多字母回答与额外核验

原三任务观测到的每条有效回答恰有一个独立大写字母。新增题中有包含 “Both A and B” 的选项。官方 GPT4Query.parse_answer 返回全部独立字母，官方 Qwen 调用方使用最后一个，仍按这一规则评分。用同一响应再取开头的选项字母，单列 [初始字母敏感性](../results/mmad7/initial_sensitivity.csv)，保留 multiple.json 逐题核对选项复述。两种解析都要求字母属于原题，官方主分不做模糊回退、不删除样本。该诊断与必须恰好只输出一个字母的格式检查分开。

[显存核对](memory.py) 解析两套 safetensors 头，逐键比较形状、精度和存储字节数，读取同机各阶段完整进程的 PyTorch 显存峰值。现场设备总占用包含 CUDA 上下文等，不能和张量峰值直接相减来给某算法定价。

[四项和三项的配对效应差](contrasts7.py)及[分来源表](tables7.py)在本次运行中单独生成，复验脚本已合并这两步。全量结果出来后追加的对照仅用于探索，沿用同一分层与簇重抽。固定 11 行主表及首要对照保持原协议。
