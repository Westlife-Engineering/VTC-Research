# Z2 整图与四块独立编码

2026-12-28，gpu41，Tier 3 本地 CPU 预检。假设为 workspace-inference。在相同像素和图像视觉token预算下，正常参考和待检图保持一致的视觉塔上下文范围，可能使基于两图比较的属性判断更可靠。

## 实现与开销

[TileHost](../lt/tile_views.py) 包装同一个 [Host](../lt/host.py)。原始 RGB 经原路径一次双三次插值至 448×448。W 读取原始整图缓存。T 在 448 图像上按左上、右上、左下、右下切成四个不重叠的 224×224 块，无补边、重采样或放大。每块分别使用同一冻结塔，批量 1，处理器关闭再次缩放。每图均有 200,704 个 RGB 像素、1,024 个 14×14 图像块和合并后 256 个视觉token。

|组合|待检图|首张正常参考|两图从零编码的视觉塔调用次数|
|---|---|---|---:|
|WW|整图|整图|2|
|WT|整图|四块|5|
|TW|四块|整图|5|
|TT|四块|四块|8|

Qwen2.5-VL-7B-Instruct 版本 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，Transformers 4.49.0。上游 [modeling_qwen2_5_vl.py](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py) 的 `Qwen2_5_VisionTransformerPretrainedModel` 中，`rot_pos_emb`、`get_window_index` 和 `forward` 决定塔内坐标与窗口次序。112 像素窗口与切块边界对齐。全注意力块索引为 7、15、23、31，从 0 开始。整图全注意力长度 1024，分块时为四次 256。块内视觉位置从各自原点开始。每块提取第 16 块特征 h16，依本块窗口次序逆排一次。merger 输出 z 已恢复栅格次序。两者按全图坐标拼回 16×16，保持 h16 的 4 个子块顺序。语言端继续使用整图 `Host.text` 和 `Host.pack` 的 M-RoPE，每图仍只占一个图像位置区间。

四次调用带来额外调度与预处理，全注意力矩阵也随长度改变。像素和视觉token数量相同不代表 FLOPs 或时延相同。`trace(row)` 记录每个角色的冷启动开销，`tile_calls` 只计本进程实际新算的切块次数。缓存命中与正常参考复用应另外报告。

## 接入

`host = TileHost(host, c["tile_views"])`，要求 side=448、taps=[16]、slots=[0]，只接 prepare 与 eval。`images(row, slots, must_hit=...)` 返回普通 Routes。先用 TT 准备两侧切块特征，四组评估均要求命中。W 缺失时直接报错。T 位于原 448 缓存下独立 `tile-views-v1/`，沿用原始图像与模型键，附切块框、阶段、处理器缩放标记、塔内网格、调用次数、窗口配置和拼接版本。相同变换在四组间可重用。复用 [pixel_mirror](../lt/pixel_mirror.py) 的形状和有限性核验、原子发布与冲突检查。禁止将分块结果写回整图键。

建议对同一工件按 `(WW+TT−WT−TW)/2` 度量上下文一致与混合的平均差，同时分别报告 WW 对 WT、TT 对 TW，按工件配对重抽。明确核对视觉token索引。wide 可能因参考或待检特征改变而改选，需与固定布局对照分开解释。切块边界恰与定位真值的象限边界重合，且视觉塔局部坐标重置，增益不能直接归于抽象的上下文一致性。

## CPU 证据

local-measurement。[四项测试](../tests/test_tile_views.py) 两遍通过。固定种子 42 生成 1024×1024 RGB，切块拼回后字节完全相同。独立以整图展平张量取块，对照真实处理器的四块输出，再拼回 FP32 [1024,1176]，最大绝对差 0。合成图像和展平张量 SHA256 分别为 `497eac67806bc01c5395fbaf6fbe9b147eca2e4ab8134a6c726b9c8d526d196d`、`972f9b8e43ef9764a356b796fd154b9df3673bf51868f353f44fd743f7696348`。

在本地上游 forward 中用无参数映射替换投影、注意力块和合并网络，保留真实处理器、窗口次序、位置、挂钩和逆排路径。该条件下切拼 h16 与 z 和整图完全相等。另核原始坐标下 16 参考、64 待检视觉token的语言端位置，四种组合的缓存复用与冲突拒绝。未读取真实样本、加载模型权重或接触正式特征缓存。本预检未验证真实塔输出、GPU 数值或模型效果。

原始证据位于 `$LT_ROOT/scores/tile-views-b8fc65c6-7fde-42f0-b099-7642a2259a98`，含 `test1.log`、`replay.log`、`checksums.txt`。首遍日志 SHA256 为 `9e5c2d984b24dae5fa33c0a3a02609f90c4745b2d3bb3d4fef9212ae68c92d8d`。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$LT_ROOT/scores/tile-views-$(cat /proc/sys/kernel/random/uuid)"
mkdir "$TMPDIR"
export HF_HOME="$TMPDIR/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
timeout 150 taskset -c 8-11 "$LT_PY" -B -m unittest discover -s tests -p test_tile_views.py -v
```
