# V01–03 · 异源开发范围

2026-12-27 · gpu39 · Tier 3 · local-measurement · [研究树](TREE.md)

只开放 MVTec AD 2 中已有的 87 个公开开发场景。V01 和 V02 只读既有元数据与源摘要。V03 复核选定行、文件路径和组摘要，写本地开发清单。三次均未打开图像、掩码或预测。V01、V02 旧调度器的 samples 字段默认指向 Real-IAD 清单，脚本没有使用该清单。实际数据来源见各 Run 的 dataset_revision、源码与 summary.json 中的 hashes。V03 起直接登记输入清单。

## VisA 和 MVTec AD 不重分

[V01](../runs/20261226T204456Z-gpu39-7eb2b0c314b143ed87e516dcae91032c.json) 对齐 [工业路由 E003](../../../../../industrial-visual-routing/experiments/E003-industrial-quality/results/splits.csv) 的逐产品角色计数、1cls.csv、旧库存和 [Fourier E002 迁移](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/DESIGN.md)。[逐类分母](roles.csv)和[核查代码](../../crossdata/audit.py)均可复查。此项仅判定有无合格开发正例，没有通过计数反推单图身份。

| 数据 | 原开发正常 / 异常 | 校准 | 隔离 | 原测试正常 / 异常 | Fourier E002 接受 C 组正常 / 异常 |
|---|---:|---:|---:|---:|---:|
| VisA 12 类 | 1,726 / 0 | 6,932 | 1 | 962 / 1,200 | 960 / 1,200 |
| MVTec AD 15 类 | 721 / 0 | 2,908 | 0 | 467 / 1,258 | 467 / 1,258 |

两库所有已知缺陷图都在历史测试中。VisA 两张正常图的差额也保留原角色。[Fourier E003](../../../../../fourier-anomaly-detection/experiments/E003-recursive-routing/PLAN.md)另有将这两库旧测试按组约 7∶3 分作回顾开发和复核的提议，尚不能据此重分。若未来有额外缺陷来源或明确开放的独立开发组，先核逐件身份、原始分组、封存和跨角色重复再重开。

## MVTec AD 2 复用的限制

[V02](../runs/20261226T204901Z-gpu39-038ea8cc1235463d87aed52610b1d90a.json) 复现 [P0](../../../../../fourier-anomaly-detection/experiments/E001-resolution-sensitivity/P0.md)、[旧 P2b](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/PLAN.md) 的身份和 [16 张参考库](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/redistribution/prepare.py)。核历史文件链见 [GPU39](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/GPU39.md)。复查已同步的 a387cf40 及 ea3732f7 项目声明，含主线 97e377af。四类已用于 [同场景换光](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/illumination/PLAN.md)，其他库迁移时 AD 2 只参加排重。Fourier E003 未指定 AD 2 新批次，且明确不能把整库视作未见。未查到上述四类原开发组另有封存声明。此核查不涵盖仓外未同步声明。

| 产品 | 原图宽×高 | 模式 | 训练正常减旧库 | 排除验证 | 开发正常 / 异常 / 其中微小 | 每组光照 | 开发图 |
|---|---:|---|---:|---:|---:|---:|---:|
| Fabric | 2448×2048 | RGB | 387−16 | 43 | 11 / 15 / 14 | 6 | 156 |
| Rice | 2448×2048 | RGB | 313−16 | 35 | 7 / 15 / 12 | 6 | 132 |
| Sheet Metal | 4224×1056 | 灰度 | 137−16 | 19 | 4 / 15 / 8 | 6 | 114 |
| Vial | 1400×1900 | 灰度 | 291−16 | 41 | 5 / 15 / 1 | 7 | 140 |

[四类记录](a2.csv)来自[逐项核验](../../crossdata/a2.py)。每类旧 queries、cal、bank 的 RGB 集合摘要和 [dev-inputs.csv](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/results/migration/dev-inputs.csv) 一致。前 3 个旧参考在 16 个旧库中。138 张验证正常、64 张旧库、Can、Fruit Jelly、Wall Plugs、Walnuts 全类和两个私测目录全部排除。

- **分组。** 继承产品、官方分区、good/bad、场景编号的组合键。每组各光照恰一张，同组标签及微小标志一致，原掩码非零占比严格介于 0 和 0.25% 之间为微小。27 正常、60 异常中有 35 个微小异常。以 regular 每场景一次为主，其他光照只作同组重复。键代表发布场景，缺少独立实物序列号，不能由键推出物理上互不相关。P0 暴露记录为 unknown，后续已明确用于开发。
- **排重。** 1,808 条训练、验证、开发元数据全部与原库存路径、大小和文件摘要一致。与四库 27,515 张库存、原 Real-IAD 15,335 条和其余 135,715 张记录按各自 RGB 摘要模式及文件摘要核对，未见跨组精确重合。四库[近重复筛查](https://github.com/Westlife-Engineering/VTC-Research/blob/ea3732f7b2be189f06b810ffdf6008bcfe5632db/topics/projects/fourier-anomaly-detection/experiments/E002-signal-localization/transfer/OVERLAP.md)的隔离阈值 9 对、宽松阈值 75 对均在 Vial 同一场景内部。仅检查已有候选及阈值，不能排除裁切、移位或同一物件重拍，Real-IAD 跨库仅核精确重复。
- **再分配。** [V03](../runs/20261226T205051Z-gpu39-cf54d569ddeb4d1db8e16f979d6d16f1.json) 用[导出器](../../crossdata/select.py)从每类官方训练正常剔除旧前 16 组，再按 SHA256(`IED/E001/V02/42/` + group) 升序取 1–8 参考、9–24 拟合，逐组复核 V02 预定摘要。只用原 P2b 公开开发查询。仓外 V03 Run 的 a2.jsonl 为 183 组 638 行，SHA-256 为 `872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d`。后续每次解码再核文件和带宽高前缀的 RGB 摘要，掩码只在评分阶段核。若角色、来源或摘要变化则停止并重审。

## 来源与使用

MVTec Software GmbH © 2025。依[官方许可和评测说明](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)及 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，限本次非商业研究。若分享改编数据需署名、标明修改并沿用相同许可。只发布统计和代码，不提交原图、衍生图或私测评测。本地 SOURCE.txt 记录两个社区镜像，ZIP 目录摘要和 CRC 已由旧审计记录，未核官方原始压缩包。本次重验 SOURCE.txt、readme.txt 和 license.txt 摘要。数据引用为 Lars Heckler-Kram、Jan-Hendrik Neudeck、Ulla Scheler、Rebecca König、Carsten Steger，[The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection](https://arxiv.org/abs/2503.21622)，2025，[期刊版](https://doi.org/10.1007/s11263-026-02743-0)。
