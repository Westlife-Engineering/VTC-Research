# T03 · 在视觉块边界停止与继续

适用本机锁定的原版 Qwen2.5-VL-3B-Instruct，Transformers 4.51.3，CUDA FP16、eval、单张 RGB 方图、每次一件。每边须至少 56 像素且为 28 的整倍数。开发验证限 392、672、1008。依赖该版视觉块的窗口次序、旋转位置编码、16 个头、1280 维和四个全注意力块，未测试训练、视频、矩形或多图。

```python
import torch
from kernels import packed
from vision import prefix

# engine 为本实验 Engine，rgb 为 PIL RGB
state = packed.start(engine, rgb, side=672, check=True)
packed.advance(engine, state, 16)
b16 = state.raster()                 # N × 4 × 1280，恢复栅格次序
packed.advance(engine, state, 24)   # 只执行块 17–24
b24 = state.raster()
packed.advance(engine, state, 32)
with torch.inference_mode():
    visual = prefix.merger(engine, state)

# 另一次独立的全图调用，含完整语言输入构造
p = packed.prepare(engine, rgb, 672, taps=(16, 20, 24))
with torch.inference_mode():
    first = engine.read(p)
```

`advance` 原位推进至指定 1 起始层数。不要复用已推进的游标去取较早层，不要在层间切换后端。`check=True` 对实际 HF 窗口累计偏移逐一核验并检查位置置换，在新网格上先启用。未指定 `tile` 时局部块按窗口实际长度分组。`tile=64` 仅在原窗边界与 64-patch 整倍位置重合处切分，段内不同原窗以布尔掩码隔离。`tile=0` 按网格和设备缓存整张稠密掩码。将同一参数传给每次 `advance` 或 `prepare`。全图注意力块保留所有连接，前两种模式不建全真掩码。保留原始图像处理、视觉层参数、语言提示及文字位置，未修改任何共享模型类或实例方法。

基线采用 [E001 Engine](../engine.py) 或 [原始前缀](../vision/prefix.py)。分组参考 [E008 的训练实现](../../../../fourier-backbone-landscape/experiments/E008-qwen25vl-3b-fourier-finetune/fourier_training.py#L96-L169)，按固定网格生成长度表，避免每个视觉块将 CUDA 累计偏移复制回主机。上游 [4.51.3 实现](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py#L272-L312)创建完整布尔张量并按窗填充。这里直接核对 gpu39 已安装的同版本文件。输入一致并不保证不同 SDPA 分块顺序下的浮点结果相同。

## 复现

在 E001 实验根目录执行 `PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" ~/vtc-envs/fourier-llava/env/bin/python -B -m unittest kernels.test_packed`。CPU 测试比较真实窗口长度下的稠密与分组 SDPA（含边缘和非连续 QKV），逐元素核对缓存掩码。GPU 命令、父记录与快照以[子树](../results/kernels/TREE.md)所列 Run 为准。

- [quality.py](quality.py) 仅用前两类 ref、fit、dev，预测依角色排序。每件保存输入和特征哈希，首件参考及首件开发图另存逐层张量。
- [scoring.py](scoring.py) 按 ID 比对输入、位置、首层长度，原生首分及逐块直接分需与 E01 相等。frozen 采用原生阈值、门控和归一统计，packed 字段代表该次相应的替代后端重拟合，具体名称见 alternative。
- [pair.py](pair.py) 在调度器同一卡锁内按后端启动独立进程。[bench.py](bench.py) 将计时和 profiler 分离。每份计时完整保存 T01 口径的 plan、latency、occupancy 和摘要，逐件核对分数与触发决策。预计算参考库及固定网格的构建不在稳态时延内。GPU 峰值包括所有常驻库和整模型。Profiler 用 CPU 侧算子事件和输入形状核对内核，事件计数不解释为 CUDA 同步次数。
- [paired.py](paired.py) 用质量表重查计时请求与 T01、T02 重叠臂，按工件配对正反两遍，分别统计继续与停止时的额外成本。mixed 在同一进程内对 392 用缓存、672 用分组，逐图校验原版分数。后端仅由输入大小确定。
- [export.py](export.py) 从锁定的登记与仓外产物复建紧凑表。Run 结束后在实验根目录运行 `python3 -B kernels/export.py`。脚本核验登记中的摘要、产物清单和抽取的数据文件。数值与时延复测分开，结果和边界见[分支报告](../results/kernels/REPORT.md)。
