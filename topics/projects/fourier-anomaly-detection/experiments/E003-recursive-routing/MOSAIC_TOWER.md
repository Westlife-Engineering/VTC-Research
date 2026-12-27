# R97 变分辨率视觉塔

[实验设计](records/R97.md) · [前向入口](mosaic_tower.py) · [合成测试](test_mosaic_tower.py)。本页是 Tier 2 静态核对。合成测试、原检查点等价性、任务质量和时间均为 `unverified`。下述形状与代价是按源码推导的 workspace-inference。

## 接口

```python
import mosaic_cues as cues
import mosaic_tower as mt
from frontend import score

pair = mt.views(rgb)
fine = cues.choose(cues.cues(pair, methods="residual"), method="residual", k=16)
p, keep, info = mt.prepare(host, pair, fine, corner=0, check=True)
diff, yes, no, pos = score(host, p, keep, audit=True)
```

- `mt.views` 直接调用 [mosaic_cues.views](mosaic_cues.py)。传入原始 PIL RGB 时从原图分别双三次缩为 672²、336²。传入已缩的 RGB 二元组则检查尺寸、直接复用，调用者负责来源及复核。在线从原始内存 RGB 开始计时，包含生成两个视图、难度估计及选区。
- `layout(fine, corner=0)` 接收 12×12 的 NumPy 或 CPU Torch 布尔矩阵，True 代表细格。令细宏格数为 m，输出行数 k=144+3m。支持 0 至 144 全范围。8、16、32 个细宏格分别产生 168、192、240 行，进入视觉塔的实际 patch 数为 4k。
- `pack(high, low, plan)` 收取处理器的 CPU FP32 像素行。两尺度分别是 [2304,1176] 和 [576,1176]，每组四行次序不动。全细可以省去 low 的处理器调用。混合路径照常预处理两张图，只有打包后的 [4k,1176] 送往设备并转为 BF16。实际 PCIe 传输还受 dtype 转换所在设备和框架实现影响，不能直接由设备张量字节推断。
- `tower(vi, pixels, grid, plan, check=False)` 返回排序后的真实 k 行视觉输出和审计信息。只用模型本身的 patch_embed、rot_pos_emb、32 个 block 和 merger，无模型替换、全局钩子或历史查询。完整的位置画布 grid 为 [[1,48,48]]。完整坐标表也参与位置编码，塔内的隐藏行数始终是 4k。
- `prepare(host, image, fine, corner=0, check=False)` 返回兼容旧接口的 Prompt、设备端 int64 的 keep 和 info。**务必把 keep 原样交给 frontend.score**。文本、图像分隔符和 M-RoPE 坐标按原 672 模板建立。576 个视觉槽中只有 keep 指定的 k 格填入新 merger 输出，其他槽全为零并在 Host.compact 删除。LM 实际序列是 37+k。禁止省略 keep，禁止将带空槽的 p.query 当作完整旧特征做查库或质量复用。原 `prompt_signature` 的 n 与 visual_hash 对应整个占位画布，另记真实 k 和 `sha_tensor(p.query.index_select(0, keep))`。与普通 672 后选格即使同格号也不保证相同视觉输入。

## 来源、坐标与窗口

宏格 (y,x) 在 672 视图占 56×56 像素。细宏格发出其四个原始 merger 格，每格含 2×2 个 14² patch。粗宏格取 336 视图同一 (y,x) 的一个完整 merger 格，代表该宏格的全部覆盖范围。角号 c 按左上、右上、左下、右下依次为 0 至 3。固定粗格代表坐标为 (2y+⌊c/2⌋, 2x+c mod 2)。视觉四个 patch 的旋转位置与 LM 的代表格号一并使用这个原始 672 位置。这里使用原有离散格点，未插值到几何中心。

主角号 0 的代表中心相对 56² 区域中心沿两轴各偏 −14 像素，角号 3 各偏 +14。切换角号不改变所取两尺度像素组的多重集、窗口归属、长度或细宏格。它可能改变局部次序、相对旋转位置、后续融合与 LM 因果顺序。角号消融检验以上联合变化，不能独立归因于 LM 位置。

`Layout.fine` 为细宏格原号升序。keep 为输出在 24×24 画布上的真实原号升序。source 同顺序编码像素来源，0 至 575 为细视图原格，576 至 719 为粗视图宏格号加 576。保留行按原 4×4 merger 局部窗口编号稳定排序，`keep[window]` 为窗口访问的真实原号。一个原窗口有四个宏格，若其中 t 个细化，则包含 4+3t 个 merger 格。所有 36 个窗口都非空，cu 是含首尾的 int32 累计 patch 数，差分限于 16、28、40、52、64。全局块按模型的 fullatt_block_indexes 使用 [0,4k]。所有视觉 block 执行后才做 merger，再以窗口排列的逆置换还原光栅顺序。

## 验收

1. 合成测试使用可追溯的行号输入、真实 HF 小维度随机初始化视觉模块和 32 层记录输入的轻量替身。覆盖全粗、全细、边缘预算、非连续布尔图、四种角号、原始坐标、整组 patch、真实 Host.compact、错序与非法输入。待授权的非计时段命令为 `"$PY" -B -m unittest test_mosaic_tower`，未运行。测试无检查点与真实样本。
2. 真实全细对照以同一原始 RGB 分别调用 `frontend.prepare(host, rgb, check=True)` 与本实现，检查 keep 等于 0 至 575，并调用 `mt.assert_full(p, legacy)`。它按字节核所有输入、掩码、位置、嵌入、视觉和 qpos，另查模板与其他 Prompt 字段。原路径 keep=None 与新路径完整 keep 的选后输入、原位置、Yes、No 与分差均应独立复算。没有真实验收前不能称逐位复原。
3. `check=True` 会独立过滤 HF 原 672 窗口序核对局部顺序及长度，核实际 merger 行数、有限值、还原排列和文本及视觉压缩坐标。小批建议在外层另记录 patch_embed 输入、各 block 激活长度、局部及全局边界和 merger 前后形状，核对 RoPE 取自原窗口过滤后的四行。该实现直接调用子模块，不能仅在 vi.forward 顶层挂钩判断塔是否运行。
4. info 记录 corner、fine_count、coarse_count、patch_rows、merger_rows、block_rows、global_blocks（从零计）、window_lengths（单位 patch）、source_sha 和 window_sha。两项哈希分别对 source 和 keep[window] 的连续原生 int64 字节求 SHA256。`check=True` 额外的 audit 含 packed_sha、pixels_sha、embed_sha、window_embed_sha、rotary_sha、premerge_sha、merged_sha、active_sha。依次对应 CPU FP32 打包、设备 BF16 输入、patch_embedding、窗口序嵌入、同窗口序的未拼接旋转表、末块输出、窗口序 merger、还原光栅后活跃行。跨阶段核实共有字段，额外 D2H 和哈希只作验收。
5. HF 4.49.0 SDPA 在局部块也构造 [1,4k,4k] 稠密布尔掩码，逐窗口设置可见区域。主预算为 [1,768,768]。局部掩码和变长分段没有自动获得块稀疏加速。所有实际同步、原文本处理器开销、打包、视觉和语言前向均须实测。不能把少 2/3 patch 声称为等比例节时。

## 静态定位

- 校验宿主 [ivt/model.py](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py) 的 Prompt、Host.prepare 与 Host.compact，[ivt/route.py](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/route.py) 的 reshape，以及 [frontend.py](frontend.py) 的 prepare、score。固定模型版本为 `cc594898137f460bfe9f0759e9844b3ce807cfb5`。沿用宿主的 S2Prune `_build_position_ids`，宿主登记修订为 `de3e6d497bc03e286c29fd79a3e443d76864a140`。
- 按 [env.sh](env.sh) 指定环境静态查看 Transformers 4.49.0 的 `models/qwen2_vl/image_processing_qwen2_vl.py` 中 Qwen2VLImageProcessor._preprocess，`models/qwen2_5_vl/processing_qwen2_5_vl.py` 中 Qwen2_5_VLProcessor，以及同目录 `modeling_qwen2_5_vl.py` 中 Qwen2_5_VisionTransformerPretrainedModel.forward、get_window_index、rot_pos_emb、Qwen2_5_VLVisionBlock 与 Qwen2_5_VLVisionSdpaAttention。Torch 版本约束由 Host 固定为 2.4.1+cu121。静态比对不代替设备和版本验收。
