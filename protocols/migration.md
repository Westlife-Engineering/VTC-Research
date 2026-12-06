# 2026-12 GitHub 路径迁移

迁移前的完整科研记录固定在 [ba82ee2](https://github.com/Westlife-Engineering/VTC-Research/tree/ba82ee2aa486f528ab5eedb62bfd107304d85789)。查阅历史命令时使用其原提交与当时的服务器资产路径。

## 批次间兼容

新状态页具备对应 topic_id 的 YAML 前言时，读取并更新新入口。其余条目沿用下表原权威入口。迁移一个对象时一并更新链接和调用方；两个位置只写一处。尚在运行的作业在原检出完成，运行产物路径继续按 manifest 解析。

| Topic | 原权威记录 | 目标权威记录 |
| --- | --- | --- |
| `coarse-to-fine-feature-expansion` | `topics/coarse-to-fine-feature-expansion/LOG.md` | `topics/archive/coarse-to-fine-feature-expansion/STATUS.md` |
| `freq-spatial-hybrid-vtc` | `topics/freq-spatial-hybrid-vtc/LOG.md` | `topics/archive/freq-spatial-hybrid-vtc/STATUS.md` |
| `fourier-backbone-landscape` | `topics/fourier-backbone-landscape/STATUS.md` | `topics/projects/fourier-backbone-landscape/STATUS.md` |
| `fourier-any-budget-native-res` | `topics/fourier-any-budget-native-res/STATUS-V2.md` | `topics/candidates/fourier-any-budget-native-res/STATUS.md` |
| `fourier-hybrid-linear-backbone` | `topics/fourier-hybrid-linear-backbone/STATUS-V2.md` | `topics/archive/fourier-hybrid-linear-backbone/STATUS.md` |
| `fourier-channel-space-asymmetric` | `topics/fourier-channel-space-asymmetric/STATUS-V2.md` | `topics/candidates/fourier-channel-space-asymmetric/STATUS.md` |
| `fourier-unified-gen-understanding` | `topics/fourier-unified-gen-understanding/STATUS-V2.md` | `topics/candidates/fourier-unified-gen-understanding/STATUS.md` |
| `address-content-decoupled-vtc` | `topics/address-content-decoupled-vtc/STATUS.md` | `topics/candidates/address-content-decoupled-vtc/STATUS.md` |
| `marginal-error-routed-video-dit` | `topics/marginal-error-routed-video-dit/STATUS.md` | `topics/candidates/marginal-error-routed-video-dit/STATUS.md` |
| `prefix-compatible-tiered-visual-kv` | `topics/prefix-compatible-tiered-visual-kv/STATUS.md` | `topics/archive/prefix-compatible-tiered-visual-kv/STATUS.md` |
| `hardware-sparse-forcing-vtc` | `topics/hardware-sparse-forcing-vtc/STATUS.md` | `topics/archive/hardware-sparse-forcing-vtc/STATUS.md` |
| `elastic-freq-spatial-interface` | `topics/elastic-freq-spatial-interface/STATUS.md` | `topics/surveys/elastic-freq-spatial-interface/STATUS.md` |
| `block-local-freq-spatial-vtc` | `topics/block-local-freq-spatial-vtc/STATUS.md` | `topics/surveys/block-local-freq-spatial-vtc/STATUS.md` |
| `freq-vs-feature-pyramid-vtc` | `topics/freq-vs-feature-pyramid-vtc/STATUS.md` | `topics/surveys/freq-vs-feature-pyramid-vtc/STATUS.md` |
| `wavelet-geometric-vtc` | `topics/wavelet-geometric-vtc/STATUS.md` | `topics/surveys/wavelet-geometric-vtc/STATUS.md` |

## Fourier 实验身份

| ID | 原代码位置（相对原 experiments） | 目标目录 |
| --- | --- | --- |
| E001 | `v2-lmms-clean/` | `E001-qwen-fourier-reproduction/` |
| E002 | `fourier-llava/` | `E002-llava-fourier-budget-sweep/` |
| E003 | `other-algorithms-baselines/` 的主比较与审计 | `E003-llava-baseline-comparison/` |
| E004 | 同目录 diagnostics 的 RefCOCO 实验 | `E004-refcoco-position-mapping/` |
| E005 | 同目录 diagnostics 的 ScienceQA 实验 | `E005-scienceqa-preprocessing/` |

历次诊断有源文件与数据哈希。E004 和 E005 共享的原始实现和验收档案只保存一份。
