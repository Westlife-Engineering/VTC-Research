# P55+ 产品重抽的无损存储

新 replay 入口应使用自己的 bootstrap 与 joint tag，并通过独立名称（如 `_p55_te_bootstrap`）把 P33 的 `te_bootstrap.py` 注册到 `sys.modules`。按类 P52 的入口完成原有 stage 绑定后，再安装存储层。每次从新 CPU 进程调用入口。

```python
from operations import compact_draws

joint.boot = boot
compact_draws.install(boot)
```

如果入口把 `extension/operations` 加入了 `sys.path`，也可直接 `import compact_draws`。安装修改该私有模块的 `spec`、`build`、`read`。P33 的 `run` 继续编排任务、抽样、核对 bitwise 探针并签收。原有索引、科学参数、权重、信号、`roc_denominator.npy` 和 joint 接口沿用原路径。安装检查私有模块注册、P33 源码 SHA-256、函数所属模块和 tile 尺寸。上游变更时需重新核对两个替换的函数。旧运行继续从自己的历史入口读取。

## 格式、签收和恢复

- `groups/<category>/<first>.zst` 存一个 zstd 帧。编码按产品顺序去重完全相同的原始行，用小端 `uint16` 行号保存原顺序。唯一行按字节平面重排，并比较原字与相邻唯一行间的无符号模减差分，取最小压缩帧。平局取原字。FP64 差分只处理 `uint64` 位模式，恢复用模加法。
- `spec.compact_draws` 固定本实现 SHA-256、libzstd ABI 名与版本、压缩级别、变换、平局顺序和格式。原 bootstrap spec 继续绑定 P33 源码、入口来源与科学输入。tile 旁 `.json` 的 `key` 绑定 spec digest、类别与行区间，`data` 绑定磁盘压缩帧，`raw_sha256` 绑定每一行每一抽的 C 顺序原始位串。tile 回执同时记录变换和唯一行数。最终 `accepted.json` 绑定每份 tile 回执。
- 新写入采用同目录暂存、刷盘、只读权限和无覆盖原子发布。回读时验证压缩 SHA-256、帧长度与解压长度、行号界限、对齐与原始 SHA-256，然后签收。已有回执的断点恢复执行同样的回读校验。若进程在压缩文件发布后、tile 签收前中断，续跑先用原流程重新计算和编码，再核对原位遗留帧，随后补签回执。已损坏、截断或输入漂移的 tile 会失败并保留现场。强制终止后遗留的同目录 `.partial` 可在核对运行和进程状态后单独清理。
- `paired --verify` 重算原算法输出，并与已签收的原始 SHA-256 比对。它同时重新解码既有帧并核验压缩和原始摘要，无须创建第二份压缩文件。joint 逐 tile 核对最终回执覆盖、tile 回执、压缩帧和原始位串。正式写入沿用 P33 的 10 GiB 实际磁盘余量门槛。

## 内存

joint 的读取返回已解码的只读、对齐、C 连续原生 dtype 数组，保留全部表以供 C++ 指针访问。读取峰值包含全部解压表（按各库尺寸估算约 1–5 GiB）、单 tile 的解压工作区与后续 joint 自有索引和缓冲。读 tile 时使用 1 个压缩帧和至多两份唯一行数据及正在生成的输出。写入每个并发 worker 额外需要若干 tile 大小的压缩和校验工作区。满 tile 原始数组约 15.6 MiB（`uint32`）或 31.3 MiB（`float64`）。复验只逐 tile 校验和重算。原 joint 已使用 fork，表在 worker 中保持只读。

## gpu41 小样本核查

`local-measurement`，2026-12-18，gpu41 CPU，`runtime.sh` 的 `$PY`，系统 libzstd 1.4.4，压缩级别 3。每库仅抽查签收键排序后的首、中、尾 tile，按三份原 `.npy` 和三份新 `.zst` 的字节和计算比值。新回执只占少量 JSON，未计入两侧字节数。这些是样本比值。

| 数据集 | P52 签收 Run | tile 位置 | 原字节 | 压缩字节 | 原/压缩 |
| --- | --- | --- | ---: | ---: | ---: |
| VisA | `20261218T115223Z-gpu41-bd3fbdf771db4877967017edd46290a2` | `00/0000000`、`06/0038912`、`11/0016384` | 37,707,228 | 3,439,422 | 10.963× |
| MVTec | `20261218T115145Z-gpu41-b0416e0513bf40a988b731db0e28a1d8` | `00/0000000`、`05/0012288`、`14/0018432` | 44,966,856 | 1,603,427 | 28.044× |
| KSDD2 | `20261218T115057Z-gpu41-80e8370f029d4658a83eed15912564bb` | `00/0000000`、`00/0043008`、`00/0086016` | 77,094,912 | 22,869,185 | 3.371× |

按原签收验证每个 tile 的回执和原 NPY 摘要，九份解码结果与原始位串逐字节一致。各库首份压缩副本的末字节翻转均被压缩 SHA-256 拦截。独立小测进程峰值 RSS 为 206,332 KiB，计入压缩、回读、原始 NPY 映射和逐位比较。数据来源位于 `$R/runs/<Run>/accepted.json` 和其中签收的 `groups`。小试命令 `"$PY" -B "$R/tmp/compact-draws.klDuJWzt/measure.py"` 与逐 tile 日志 `measure.log` 在同一个 scratch 目录。

单元测试覆盖私有模块隔离和 fork worker、原始位串含 FP64 特殊值与模差分、缺回执帧恢复、带回执重启、复验重算、joint 读取和篡改拦截，五项通过。运行方法如下。

```bash
source topics/projects/industrial-visual-routing/experiments/E006-diversity-anomaly-suppression/runtime.sh
"$PY" -B -m unittest discover -s "$E6/extension/operations" -p test_compact_draws.py -v
```

目前验证范围是 CPU 小样本和入口替换测试。P55+ 全量重抽、C++ joint 组合和实际全库内存仍待正式 run 验证。
