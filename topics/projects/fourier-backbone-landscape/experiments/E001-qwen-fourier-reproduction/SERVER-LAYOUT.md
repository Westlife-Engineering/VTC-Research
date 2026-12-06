# AutoDL 4090 服务器目录与迁移记录

2026-12-03 从 GitHub main 克隆，基准提交为 `29e759f69a7d5051db1378005f6ca7c65ea1aa0c`。本次工作限于服务器仓库整理。未启动 GPU 评测。

| 内容 | 服务器位置 |
|---|---|
| 唯一项目源码、插件、配置、紧凑摘要 | `/root/autodl-tmp/VTC-Research/topics/projects/fourier-backbone-landscape/experiments/E001-qwen-fourier-reproduction/` |
| 固定版本上游源码与构建材料 | `/root/autodl-tmp/vtc-lmms-clean/src/` |
| 权重、分片、离线挂载和缓存 | `/root/autodl-tmp/vtc-lmms-clean/{models,data,datasets,hf}/` |
| 原生结果、逐题记录、trace、历史压缩包 | `/root/autodl-tmp/vtc-lmms-clean/{logs,tmp}/` |
| 系统盘环境 | `/root/vtc-lmms-clean/env` |
| 全文件清单、逐文件比对、旧源码备份 | `/root/autodl-tmp/vtc-lmms-clean/migration-29e759f/` |

迁移前递归清点两个旧目录及 Git 实验目录中的 37,970 个文件或链接，不沿符号链接重复遍历。Git 实验目录原有 41 个文件，其中 30 个字节一致、5 个仅换行符不同、4 个只在仓库中、2 个有内容差异。两处均选择 Git 版本，setup.sh 包含 PyArrow 和 decord 修复，stage2_eval.py 包含 W1 原生 DEBUG 日志参数。逐项记录见仓外 comparison.json 与 inventory.tsv。

归入资产清单、七分片校验脚本、MME 源图统计、两库冒烟诊断摘要。旧路径的项目脚本和插件以符号链接回仓内。历史中断、日志切换和临时报表脚本留在外部 tmp。lmms-eval 和 Fourier 保留外部固定版本源码。

Stage 2 调度器只检查系统盘剩余 5 GiB、数据盘剩余 10 GiB。Stage 1 历史脚本和旧结果保留原预算。Stage 2 默认向仓外写原始逐题 JSONL 与计时记录，向仓内写紧凑摘要。旧 W1 中断目录含 2,614 条回答，续测应使用新运行标签或先归档旧原始目录。

根 .gitignore 的 22 个应忽略路径和 10 个应保留路径已用 git check-ignore --no-index 验证。插件源码、紧凑 JSON/CSV 与原有调研目录中的策展 JSONL 仍可追踪。git ls-files -ci --exclude-standard 为空。离线验证覆盖原生 CLI 帮助、按实际注册顺序加载适配器、Python 语法与 shell 语法。
