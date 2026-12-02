# Fourier 细粒度补测实验记录

## 2026-12-03 · gpu39 首轮

- 用户授权资产拼装、隔离环境、RefCOCO 回环与单卡低分辨率 Smoke，上限 80 GiB、4 GPU·小时。00:45 前后复查 10 卡全部空闲。每个推理进程启动前复核显存、利用率与计算进程。
- 运行根目录为 `/home/zengzx/vtc-fourier-eval/`。固定清单见 [assets.json](experiments/configs/assets.json)，下载与安装原始日志分别为 `logs/assets-01.log` 和 `logs/setup-01.log`。
- 首轮完成。34 个文件全部校验通过，四臂真实图像推理与 RefCOCO 真值回环通过。合成数字置零对照出现预期退化。Dense 在真实题上返回越界整数框，下一阶段需先确认 RefCOCO 协议。原始运行目录、计时边界及结果见 [BASELINES.md](BASELINES.md)。
- CPU 准备已完成。按完整来源组固定 [首轮切片](experiments/configs/pilot-v1.json)：DocVQA 40 题 / 6 个源文档，OCRBench 40 题 / 39 张图，RefCOCO 39 条表达式 / 11 张图，已排除用于 Smoke 的整张 RefCOCO 图。清单仅用于试跑，按固定哈希选组，未做子类配额。GPU 推理待执行。归一化坐标[计分入口](experiments/scripts/refcoco_score.py)已通过 6 个边界用例并重放 5 条已有输出，IoU 与原记录一致。
