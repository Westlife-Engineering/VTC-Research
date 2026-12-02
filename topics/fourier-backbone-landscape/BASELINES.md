# Fourier-Qwen2.5-VL-3B 首轮基线记录

## 2026-12-03 · gpu39 单卡低分辨率 Smoke

**结论**　四条核心路径均在 RTX 2080 Ti 上完成一次真实图像推理，RefCOCO 归一化框的真值回环通过。原版权重在本题的三条路径都输出了超出 [0,1] 的坐标。各库小切片仍需先确定 RefCOCO 的坐标协议。当前覆盖仅为单图、单一像素档。

### 资产与环境

`local-measurement`。34 个文件合计 17,301,338,025 字节，普通 Git 文件按 blob SHA-1 验证，LFS 文件按 SHA-256 验证。两套权重各 824 个张量，分片键集与各自索引一致。DocVQA validation 5,349 行、OCRBench test 1,000 行、RefCOCO val 8,811 条区域记录，后者按表达式展开后另行计数。服务器实验目录实际占用约 28.23 GiB，上限 80 GiB。[固定版本清单](experiments/configs/assets.json) · [资产清点](experiments/runs/inventory-20261203.json)

隔离环境 Python 3.11.9、torch 2.5.1+cu118、torchvision 0.20.1+cu118、transformers 4.51.3。首轮使用单卡、FP16、SDPA、greedy、自然停止和最多 64 个新 token。各臂使用 W0 处理器、W0 对话模板，固定 min_pixels = max_pixels = 256 × 28²。原图为 640 × 428，图像张量摘要及原始网格相同。编译列表含 sm_75。安装过程先下载 CUDA wheels，通用依赖改用已预取的本地 wheels，最终 pip check 通过。[环境快照](experiments/runs/environment-20261203.txt) · [执行计划与源码修订](experiments/GPT-EXP-PLAN.md)

### 真实图像检查

`local-measurement`。RefCOCO val 第一个分片首个区域的第一条表达式，主键为图像 COCO_train2014_000000580957.jpg、question_id 1537681、expr_idx 0。输入网格为 [1,26,38]，压缩后的网格为 [1,16,24]。视觉编码器输出、压缩后特征与每个生成步的原始 logits 均通过有限值断言，模型实际接收的视觉嵌入数等于文本中的图像占位符数。

| 独立进程 | 权重 | 实际视觉 token | 解析坐标 | 单题 IoU |
| --- | --- | ---: | --- | ---: |
| Dense | W0 | 247 | [386,0,532,97]，越界 | 0 |
| 官方 Fourier，ratio=2/3 | W1 | 96 | [0.758,0.002,1.000,0.346] | 0.7265 |
| 官方 DCT，ratio=2/3 | W0 | 96 | [387,0,532,109]，越界 | 0 |
| 同格 adaptive_avg_pool2d | W0 | 96 | [385,0,532,79]，越界 | 0 |
| Dense 视觉特征置零 | W0 | 247 | [0.38,0.45,0.67,0.59]，与目标无交集 | 0 |

官方归一化 xyxy 提示下，已知框序列化、解析、官方 IoU 聚合得到 1.0。无效预测保留在分母，按当前协议计 0。原版权重给出的整数坐标究竟基于哪一尺寸尚待验证。正式评测可保留归一化协议观察格式失败，或另设显式像素提示与输入尺寸换算的协议，单独报告。合成数字图上，正常 Dense 读出 730582；同图、同 prompt 的置零臂输出 123456789，exact match 从 1 降到 0。[逐臂原始输出](experiments/runs/smoke-20261203.json) · [视觉置零对照](experiments/runs/digits-20261203.jsonl)

单题四臂 PyTorch 峰值 allocated 均为 8,131,575,808 字节（7.57 GiB）。记录的 generation_seconds 覆盖带诊断钩子的自然长度生成，包含同步与有限值检查；各臂输出长度不同。固定长度测速、峰值分辨率、高分辨率 OOM、三个基准的质量分差均待测。

### 复核入口与下一检查点

- 远端根目录 `/home/zengzx/vtc-fourier-eval/`。实际运行顺序为 `python3 fetch_assets.py`、`env/bin/python verify_inventory.py`、`bash run-smoke-lf.sh`、`bash run_smoke.sh digits`。后两个启动器各臂在独立进程中运行，逐臂重新筛选空卡。首组依次启动五个进程，第二组启动两个。每次只占一张卡。
- 原始日志在 `logs/assets-01.log`、`logs/setup-01.log`、`logs/wheels-01.log`、`logs/finish-env-01.log`、`logs/inventory.json`、`logs/smoke-20261203-005730/`、`logs/smoke-20261203-005901/`。两个 Smoke 运行窗口合计约 66 秒墙钟（含加载与启动开销），单卡串行，处于 4 GPU·小时上限内。[推理入口](experiments/scripts/smoke.py) · [空卡检查与调度](experiments/scripts/run_smoke.sh)
- `Resources=ready` 限本轮资产与低分 Smoke，`Execution Milestone=smoke-passed`，`Latest Run Outcome=passed`。已有实验未覆盖 512/1024/2304 档、Arm 2b 或 Phase 2–3。下阶段决策为是否先做单卡升档定容，以及 RefCOCO 是否增加独立像素协议。
### 首轮复核

独立复核检查了输入哈希、网格、占位符、单题输出和推理入口。各臂峰值 allocated 的统计窗口自进程启动起，包含模型加载。后续比较推理阶段增量时，应在加载后记录基线并重置峰值。归一化框质量评测还需在逐题记录中拆分解析失败、退化框与越界框，本轮 Smoke 仅记录解析坐标与 valid_bbox。

复核发现两份 generation_config.json 的哈希不同。回读两个固定版本后确认，BOS/PAD 均为 151643、EOS 均为 [151645,151643]、重复惩罚均为 1.05、temperature 均为 1e-6；推理入口显式设定 do_sample=False。W1 生成配置另含 attention 实现字段，两份生成配置所记 Transformers 版本也不同；本轮从同一 4.51.3 环境以显式 SDPA 加载模型。
