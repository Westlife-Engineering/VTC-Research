# E009 复核入口

本轮在 gpu41 独立工作树执行，起点为 [4abc730](https://github.com/Westlife-Engineering/VTC-Research/tree/4abc7300ab36e9f0c161b59f9b2d28ed59b04982)。下列命令以 E009 目录为当前目录。首个配置保留四卡授权，随后用户解除卡数限制。扩卡只重排未完成 ID，参数、权重和判分方式保持不变。

## 已执行的步骤

```bash
P=$HOME/vtc-envs/block-local-official/s2prune/bin/python
A=$HOME/VTC-Research-routing/.tmp/ivr/analysis/bin/python
T=$HOME/VTC-Research-routing/.tmp/ivr/tools/bin/python
B=$HOME/vtc-runs/fourier-industrial-ad/E009/20261222T060543Z-gpu41-01c70517a1844a30a35d5587a7ce77b2
export PYTHONDONTWRITEBYTECODE=1
"$P" inputs.py "$B" 0 1 2 3
"$P" -u run.py --phase check --config resolved.json
"$P" -u run.py --phase smoke --config resolved.json
"$A" -m unittest -v test_analysis
"$P" preflight.py
"$P" -u run.py --phase evaluate --config resolved.json
# 扩卡时停止本任务四个 worker，保留所有已写入的完整记录
mv "$B/VisA/cal" "$B/initial-four"
"$P" -u parallel.py
bash score.sh
```

这些命令记录本轮实际顺序。原目录有防覆盖检查，不能在已验收目录重跑。首次 CPU 调用早于路由测试文件就绪，报缺模块，详见 `check-1.log`。补齐后两次均通过。首次串行 FAISS 预检的源码、两库记录和收据保存在 `preflight-serial/`。随后在同一批非测试图复测，每次将 2,304 个查询向量分成 16 块并行检索，每块仍遍历完整正常库。第二次预检直接比对未分块的距离和近邻 ID，又用 [preflight.py](preflight.py) 核对两批结果。见 `check-{2,3}.log`、`smoke-{1,2}.log` 和 `preflight.json`。

原四卡调度的 `evaluate.log` 保留人工扩卡时的中断栈，`initial-four/dispatch.json` 记录四个进程的终止码。保留 Fourier 2,122 张，其余五项各 2,339 张，合计 13,817 条判分。此次扩容由 [parallel.py](parallel.py) 接续，见 `expanded.json`、`expanded.log`。每阶段检查实时占用，以 GPU UUID 隔离设备。日志中的 True 代表 Fourier，False 代表共享视觉前向的另五项。八卡时两卡跑 Fourier，六卡跑原版 3B。各产品建库在本进程内共享，跨进程及阶段可以重复建库，验收要求同一产品的两套库哈希分别一致。

## 证据定位

[证据清单](results/evidence_inventory.csv) 的路径相对上方 B，含文件字节数及 SHA-256。原件留在 gpu41。可用工作树内的 [resolved.json](resolved.json) 读取根目录。文件在执行盘可用，未声称另有独立持久副本。

- 每库 `cal/` 和 `test/` 下的 `shards.json` 绑定物理进程、完整 ID 列表和原始文件。`worker-*/` 保存本次分片，`initial-four/` 保存扩卡前分片。根下 `0.jsonl` 为官方 Fourier，`1.jsonl` 至 `3.jsonl` 为五项共用的三个逻辑分片，按 E005 顺序整理原始行，物理分片与逻辑分片不可相加。每条行含 run_id、dataset、split、id 和按配置命名的 methods。
- `cal/thresholds.json` 含校准数、同分数、阈值及校准误报，`accepted.json` 锁定证据哈希。每库验收后才进测试。样本原件指向 [E003 资产锁](../../../industrial-visual-routing/experiments/E003-industrial-quality/results/assets.lock.json) 中的版本，角色顺序遵循 [E005 protocol.jobs](../../../industrial-visual-routing/experiments/E005-divprune-anomaly-routing/protocol.py)。VisA 从各产品 image_anno.csv 取原始类型，保留多个缺陷的组合标签。MVTec AD 取 subtype。
- `samples.jsonl` 含原图、掩码指纹、原生像素几何、分组和角色。`decisions.jsonl` 为无 GT 的分数、冻结阈值和决定。`joined.jsonl` 才合并标签与覆盖率。原始框采用右下开区间，重心用像素中心。原像素若跨格边界，所有正面积相交格均计入。选格按行主序从 0 编号。Fourier 的 residual 为 576 个浮点值，按行主序还原 24×24，归一化和裁剪范围逐图保存。
- [模型锁](../E008-qwen25vl-3b-fourier-finetune/models.lock.json) 固定两个 checkpoint 和 [Fourier-Compressor](https://github.com/whyisverysmart/Fourier-Compressor/tree/3e30ffa8dd24fde54f1326cacf217529344f6a16) 的源文件。官方 `compress.py::compress` 内部的 `dct2` 由 [spectral.py](spectral.py) 只读观测。[routing.py](routing.py) 复用 E007 的 `features`、`select`、`signals`、`replay.route`，以及 [E006 专家锁](../../../industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/experts/assets.json)。[S2Prune](https://github.com/yuanyuanjia71-spec/S2Prune/tree/de3e6d497bc03e286c29fd79a3e443d76864a140) 的 `s2prune/qwen.py` 使用已有 SDPA 适配，现场补丁为 `S2Prune.diff`。运行快照和依赖见 `source/`、`source.sha256`、`new-files.diff`、`pip-freeze.txt`、`expert-freeze.txt` 与 `analysis-freeze.txt`。扩卡及分析文件另见清单中的各文件哈希。
- [evidence.py](evidence.py) 对每张图复算 AP、DINO 排序和 P61 的前缀差异、CP31、路由与交付行号，检查 Fourier 频谱、残差与决策。[audit.py](audit.py) 用 sklearn 和完整经验 ROC 独立核算各产品及总体点估计。[analysis.py](analysis.py) 与 [plots.py](plots.py) 分别实现统计和前四组图。

## 从现有证据重建

以下为只读原始证据的复核入口，绘图和汇总会更新派生文件。图 05 只写入执行端，案例清单随仓库保存。

```bash
"$A" analysis.py --input "$B/joined.jsonl" --out-dir results
"$A" audit.py
"$A" plots.py --results-dir results
"$A" cases.py --config resolved.json
"$A" report_tables.py
```

新实验须另分配 Run ID 并解析新的起止时间和设备，不沿用本轮的授权或时钟。图 01–04 的重建仅依赖汇总 CSV 和仓库代码。

## 收尾记录

`final-source/` 和 `final-source.sha256` 记录最终执行与分析源码。评分后只调整图 02 的单样本分档连线及图 05 的临界判分标记，重绘后再核对。用 `closeout.py` 生成设备表、阈值邻域表、证据清单及运行 manifest，通过仓库工具登记。公开 CSV 统一换行符为 LF。图 05 的原始案例和结果均保留在服务器。

初次 CPU 检查失败及扩卡中断均保留原始日志。VisA 测试验收后的临时计数脚本直接索引正常样本不存在的 micro 字段，已改为缺失取 false 并复核（`visa-recheck-2.log`）。正式评分自始用同一正常图空值约定，不受这个临时脚本影响。独立复核确认校准和测试物理记录与逻辑分片逐行相同，P61 前缀、分支与动作均可追溯，所有登记的文件哈希已回读验证。
