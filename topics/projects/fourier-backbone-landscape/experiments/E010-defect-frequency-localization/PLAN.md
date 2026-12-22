# 哪些空间频率能定位工业缺陷？

2026-12-23 · E010 · 以下为原定两库协议。环境准备后获 Tier 3 启动授权，随后追加四库。执行结论见[报告](REPORT.md)。实验独立于 [E009](../E009-industrial-ad/MMAD7-REPORT.md)。

**核心问题**　在同一张异常图内，某频带的空间响应越强，位置越可能与真实缺陷重合吗？分别观察五个频带，检查两种视觉编码器、两个数据集的结论是否一致。不预设高频最优。

## 第一轮范围

- 冻结 [DINOv2 ViT-L/14](https://github.com/facebookresearch/dinov2)（无 register）和 [CLIP ViT-L/14@336px](https://github.com/openai/CLIP)。不训练、不运行 LLM、不建正常特征库、不设压缩预算。每个模型每图一次视觉前向，所有频带共用完整 DCT。
- 沿用 [E009 单图清单口径](../E009-industrial-ad/PLAN.md) 的 VisA 和 MVTec AD 原始测试集异常图，预计分别 1,200 和 1,258 张。核对 ID、同源组、原图和 GT 版本，不混用 MMAD 标注。每图其余位置为对照，整张正常图无正例，不参与逐图定位评分。
- 两模型使用同一完整画幅，RGB 双三次缩放至 336×336，无中心裁剪，分别按模型归一化。提取最后一个 Transformer 块输出的空间 patch 行，统一在末端额外归一化和投影前取值，记录准确模块和张量位置。剔除特殊行，核对行序后还原 24×24×1024。特征在视觉上下文中形成，坐标代表原始 patch 位置。
- 原图缺陷掩码取并集，按几何映射与 24×24 网格求正面积相交。相交为正，其余为负。掩码仅用于评价。缺失、空掩码、全图为正及无效样本逐项登记，不填零分。

## 五张响应图

对每个通道的两个空间轴做 FP32 正交 DCT-II。逐通道把 (0,0) 置零，主实验和后续分组都不计 DC。令 k=max(u,v)，u、v 从 0 到 23。

| 频带 | k | 系数位置数 |
|---|---:|---:|
| 低频 | 1–4 | 24 |
| 中低频 | 5–9 | 75 |
| 中频 | 10–14 | 125 |
| 中高频 | 15–19 | 175 |
| 高频 | 20–23 | 176 |

每次只留下一个频带，其余系数在原位置置零。逆变换回 24×24，对每格的 1024 个通道取 RMS，得到一张非负响应图。等价做法是从去均值特征中减去移除该带后的重建，再取 RMS。中频为左上 15×15 去掉 10×10 的 L 形区域。按“单独提取的频带”命名，防止将保留和移除方向写反。

**预检**　五个掩码互斥且合计 575。常量图去 DC 后响应为零，单一余弦基只激活对应频带。五组带符号重建在取 RMS 前相加应恢复逐通道去空间均值的特征。检查原图边缘、细线和单格合成掩码的坐标映射。先核对少量真图和输出形状，再启动批量提取。

## 怎么读结果

1. 每张响应图单独排序，主指标为逐图 Token-AUROC，平分记半。0.5 对应随机排序。辅助报告逐图 AP 和该图正格占比，以及 R＝缺陷相交格平均 RMS / 其余格平均 RMS。分母为零时 R 记缺失。保留全体 576 格，不取 Top-K，不比较不同频带的绝对能量。
2. 每库、每模型分别汇总，图像等权平均 AUROC 和 AP，报告 R 中位数、有效分母及按产品的结果。按产品分层，同源组配对重抽 2,000 次，seed 42，给出 95% 区间。两模型共用同一批有效图。各频带用自身图内排序评价，观察规律能否跨库、跨模型复现，不用单次最高值宣称最优。
3. 每库输出五行表和区间点图。按固定种子每产品抽一张，展示原图、GT 和五张同图热力图。图示用图内百分位，评分使用原始 RMS。逐图结果、响应图、运行配置、权重与数据哈希留在执行端，轻量报告、表格和绘图脚本按项目规范归档。
4. 结论只涉及频带响应与缺陷位置的关联。正常边缘、纹理、位置和硬截频振铃也会产生响应。当前测试不判断保留该频带能否提高语言模型准确率。

## 额外实验 · 暂不执行

按原图缺陷掩码并集面积分为 <0.05%、0.05%–0.25%、0.25%–1%、1%–5%、≥5%（左闭右开）。后续若启动，复用逐图指标，给出面积组 × 五频带热力图、各组样本量和产品内趋势。本轮不进行分组计算和绘图。

## 资源与执行边界

目标 gpu41。用户不设 GPU 张数或墙钟上限。环境准备时仅授权静态准备，保留原占位进程。后续获准在 gpu41 自主完成主实验，先识别本人占位、部署后台协调和异常恢复，再交接空闲设备。最后一个 GPU 任务完成即释放。执行端保存解析后的配置、实际命令、版本和证据。

### gpu41 离线环境

在独立 shell 中运行以下命令。环境脚本只设路径和离线选项，不分配 GPU。

```bash
source ~/vtc-envs/e010/env.sh
"$E010_PY" -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'
"$E010_ANALYSIS" -c 'from scipy.fft import dctn, idctn; from sklearn.metrics import roc_auc_score, average_precision_score'
```

| 变量 | 已准备资源 |
|---|---|
| E010_PY | ~/vtc-envs/block-local-official/s2prune/bin/python，PyTorch 2.4.1+cu121、Transformers 4.49.0。视觉编码与特征导出 |
| E010_ANALYSIS | ~/VTC-Research-routing/.tmp/ivr/analysis/bin/python，NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2、Matplotlib 3.10.9。统计与绘图 |
| E010_DINO | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) · revision 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c · model.safetensors SHA-256 399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23 |
| E010_CLIP | [openai/clip-vit-large-patch14-336](https://huggingface.co/openai/clip-vit-large-patch14-336/tree/ce19dc912ca5cd21c8a653c79e251e808ccabcd1) · revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 · pytorch_model.bin SHA-256 c6032c2e0caae3dc2d4fba35535fa6307dbb49df59c7e182b1bc4b3329b81801 |
| E010_MANIFEST | E009 单图 samples.jsonl，SHA-256 b3403e19de8b472c1dcb186b93bd107830834c7e5e80bba42ead2c9db650df18。取 split=test 且 label=1 的 2,458 个唯一 ID。只复用原图和掩码，重建 336 几何，忽略旧 672 变换、预测与特征 |

2026-12-23 静态核验。Hugging Face 直连超时，DINOv2 经 hf-mirror 固定修订下载，按 LFS SHA-256 和两个配置的 Git blob ID 核验。CLIP 复用缓存并核对内容哈希。两套预处理器、Dinov2Model 和 CLIPVisionModel 已在 CPU 离线加载，视觉参数无缺失和形状冲突，CLIP 的文本与跨模态投影等非视觉主干参数不使用。2,458 对图片和掩码逐文件哈希均匹配。该准备节点尚未跑模型前向或实验预检。

执行时先将整幅图缩放到 336×336，两个处理器都显式关闭二次 resize 和 center crop，沿用各自的 rescale 与 normalize。DINO 默认裁剪至 224，务必覆盖。校验位置插值和 24×24 patch 网格，读取最后一层 block 输出并去 CLS，避免误取池化向量。两套环境可以通过无损数组分片衔接，保留逐图 ID 和轴顺序。运行前复核临时路径仍然有效。


## 2026-12-23 追加授权与口径

在原两库结果之后追加 KSDD2、GoodsAD、MVTec LOCO 和 Real-IAD，限 gpu41 已下载资源。沿用上述模型、输入、DCT、指标、重抽与排除规则。独立 Run 保存，原两库样本和统计不改变。四库只读测试图及像素标注，按库报告，不增加面积分组。

- KSDD2 以测试集非空 GT 判定异常，按图归组。GoodsAD 与 MVTec LOCO 取本地 MMAD 发布包中原有的 test 和 ground_truth 目录，不读 QA、框或问答清单。按 test 非 good 目录判定异常，LOCO 将同图的所有标注取并集并按图归组。
- GoodsAD 使用产品类别内文件名第一个下划线前的编号作为保守的分组代理，未确认该编号对应同一物理实例。Real-IAD 使用标准 realiad_jsons 下的 test 列表，排除 anomaly_class 为 OK 的视角。以产品、缺陷类型和样件目录联合归组，保留同件的所有有效视角。
- 在同一批次上连续前向两模型。首批包含四库各一张，验收后即计入全量。后续设备从共享批次队列取任务，写入完整输出并校验后才标记完成。模型与数据校验、脚本入口见[执行记录](README.md)。
