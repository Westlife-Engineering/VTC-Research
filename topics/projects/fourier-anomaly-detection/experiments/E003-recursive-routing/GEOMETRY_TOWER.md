# R108　固定 336 像素，拆分窗口、视觉旋转和语言位置

[实现](geometry_tower.py) · [CPU 合成测试](test_geometry_tower.py) · [R97 视觉塔](MOSAIC_TOWER.md) · [R97 原路径](mosaic_worker.py)。Tier 2 静态准备。形状、代价和对照含义均按源码推导，属 workspace-inference。测试、真实模型逐位对照、质量与时间均为 unverified。

## 三个独立输入

固定 336² 双三次缩放后的 24×24 个 patch。四行同组进入视觉塔，输出 12×12 个 merger 行。原号 i=12y+x，组内 patch 号 2u+v，u、v 各取 0 或 1。保留全部 144 行，所有格按原像素光栅顺序进入语言模型。W、R、L 均为 Python 整数 0 或 1。

| 轴 | 0 对应原生 336 | 1 对应 R97 左上代表 |
|---|---|---|
| W 视觉局部窗口 | 每窗 4×4 组，9 窗，各 64 个 patch | 每窗 2×2 组，36 窗，各 16 个 patch |
| R 视觉旋转 | patch 坐标 (2y+u, 2x+v) | patch 坐标 (4y+u, 4x+v) |
| L 语言 M-RoPE | 视觉行空间坐标 (y,x)，后缀从 a+12 起 | 视觉行空间坐标 (2y,2x)，后缀从 a+24 起 |

a 为第一个视觉行在未压缩提示中的零起始位置。视觉三轴位置为 (a,a+行,a+列)。视觉前文字和起始分隔符保留原三轴位置，视觉后所有文字和结束分隔符沿用相应完整画布的位置。L 同时改变视觉行和后缀的数字位置，不能把结果单归给视觉行间距。W 也改变视觉塔中的排列，浮点运算顺序可能相应变化。第 7、15、23、31 个块按零起算，始终在同一 576 行序列上做全局注意力。

## 质量调用

```python
from itertools import product
import geometry_tower as gt
from frontend import score

batch = gt.inputs(host, rgb, check=audit)
for w, r in product((0, 1), repeat=2):
    visual, info = gt.tower(host, batch, w, r, check=audit)
    if audit:
        gt.check_pair(host, batch, visual)
    for l in (0, 1):
        p, keep = gt.prompt(host, batch, visual, l, check=audit)
        if audit and w == r == l:
            gt.check_diagonal(host, rgb, w, p, keep)
        diff, yes, no, pos = score(host, p, keep, audit=audit)
```

- inputs 接收原始 PIL RGB 或 [mosaic_tower.views](mosaic_tower.py) 的 (672,336) 二元组。两张图均由原始 RGB 直接缩放。按照宿主提示分别走处理器，672 只提供模板、网格和语言位置。只有 336 的 CPU FP32 像素转为设备 BF16 的 batch.pixels，形状 [576,1176]。审计时独立走 R97 全粗打包比对 CPU 像素。调用者需保证预缩放二元组同源。
- tower 用 R97 原函数 mt.tower 进行真实 patch_embed、逐块前向、merger 和窗口逆排。四种 (W,R) 共享同一份像素，每种只在质量采集时供两个 L 读出。每个 visual 为 BF16 [144,3584]。分组顺序与旋转查表地址单独控制。统一在原 672 位置表上查旋转频率，R0 取其左上连续 24×24 个 patch，R1 每四个位置只取前两个。审计 R0 时与 HF 直接生成的原生 336 表按相同顺序逐位比较。
- prompt 返回原 [Prompt](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py) 和 keep。L0 使用 144 行画布与 keep=None。L1 复用 mt._prompt，画布为 576 行，只在 48y+2x 处写入对应 merger 行，keep 必须原样交给 [frontend.score](frontend.py)。其余 432 个空槽在 Host.compact 时删除。两臂实际传入 LM 的都是 37+144=181 行。prompt_signature 中 n 和 visual_hash 依画布而变，不能当作真实行数和活跃内容哈希。
- check_pair 重建两种提示，核紧凑后的 ID、掩码、嵌入字节完全相同，分别核视觉行与后缀三轴数字位置。check_diagonal 必须传原始 RGB，000 重新运行 Host.prepare 的 edge=336，111 重新运行 mt.prepare 的全粗左上设置。比较保留集、完整 Prompt 张量和元数据。每次 check_diagonal 额外执行一座父塔，应放在外部行数统计钩子作用域之外。最终首分、位置签名和 R97 已有读出的交叉核对由外层完成。
- prepare(host,image,w,r,l,check=False) 返回单臂 p、keep、info。此接口包含质量哈希、双模板处理及设备同步。缺少真实测时前，不由层行数或窗口数推断延迟。质量共享四次视觉前向和八次 LM 前向，单次部署需独立计费。

## 证据及验收

info 给出 w、r、patch_rows、merger_rows、block_rows、global_blocks、window_lengths。累计边界使用 int32 的 patch 数，含首尾 0 和 576。以下 SHA256 取自连续张量原始字节，与 mt._sha 同口径。

- window_sha 对应 144 个实际遍历的源格号，int64。设 s 为每窗每轴 merger 组数，按 (y//s,x//s) 稳定排序原号 i。
- rotary_ids_sha 对应源格号升序下在 24×24 merger 表中的 144 个查表号 (1+R)(24y+x)，int64。每个地址带原四个相邻 patch。实际旋转顺序为 rotary_ids[window]，R97 的 window_sha 使用这一组合地址，不能直接拿来和本轮 window_sha 比较。
- pixels_sha 对应实际 BF16 的 576 行，active_sha 对应还原光栅顺序的 BF16 144 行。两项固定记录。小批 check=True 还给 audit，包含 R97 同名 packed_sha、pixels_sha、embed_sha、window_embed_sha、rotary_sha、premerge_sha、merged_sha、active_sha。请从 inputs 开始启用审计以保留 packed_sha。
- 原 mt.tower 内置窗口审计把 W 和 R 绑定在一起。本实现独立使用 HF 窗口或 R97 过滤后的窗口核 W，临时观察模型子模块核实际 patch 嵌入顺序、每层边界及 RoPE、merger 输入和逆排。钩子在退出时清理。只在单线程调用的验收路径开启。

静态定位为 Transformers 4.49.0 的 models/qwen2_5_vl/modeling_qwen2_5_vl.py 中 Qwen2_5_VisionTransformerPretrainedModel 的 get_window_index、rot_pos_emb 和 forward，Qwen2_5_VisionRotaryEmbedding.forward 及 get_rope_index。沿用宿主的模型、精度和 SDPA 配置。合成测试复用 [R97 小型测试模型](test_mosaic_tower.py)，用独立逐 patch 坐标与真实随机 HF 小块核四种视觉输出，另以 32 层记录替身核八种提示、两条对角路径和物理调用次数。替换 672 图像内容检验泄漏，并注入后缀位置错误与非法输入。合成测试没有读取真实权重、样本或运行缓存的步骤。
