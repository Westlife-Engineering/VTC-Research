# 单件 RGB 缩放

[证据](../results/fastpixels/REPORT.md) · [决策树](../results/fastpixels/TREE.md) · [运行登记](../results/fastpixels/runs.md)

接口供本机 E001 的带锁 CUDA 进程调用。输入只允许已解码的 PIL 1024×1024 RGB。输出为新的连续 CUDA HWC 张量，通道顺序 RGB，类型 torch.uint8。尺寸限定 280、336、392、504、588、672、784、896。沿用 Pillow 12.3.0、Triton 3.1.0、torch 2.5.1+cu118 和 RTX 2080 Ti。按单设备当前串行流验证。

```python
import torch
from fastpixels import device_rgb, resize, prepare

with torch.inference_mode():
    prepare((392, 672))
    src = device_rgb(pil_image)
    first = resize(src, 392)
    if need_second:
        second = resize(src, 672)
```

- `prepare(sides, device="cuda")` 在服务初始化时运行一次。可传整数、尺寸列表或默认全部尺寸。该函数创建系数表并预热 JIT 后同步。首次进入未预热的尺寸会触发懒加载。
- `device_rgb(image, device="cuda")` 每次重新转存和上传本件 RGB。追加同件的另一个尺寸时直接复用原图张量，不从已经缩小的像素二次缩放。执行下一件务必重新上传。
- `resize(src, side)` 只缓存定点系数，不缓存工件像素，返回同一设备上的新张量。通过 `layout.rgb.copy_(first)` 可写入其他服务的静态图像缓冲，此后直接调用 `layout.state()`。如调用 `layout.begin(im)` 会再次走 PIL 路径。拷贝及随后的视觉编码需计入使用它们的服务时间。
- 不支持其他输入尺寸、浮点图像、透明通道、任意 box、不同滤镜、视频或未检查的平台。输入模式不符合约定时直接拒绝，调用方可自行选择原 PIL 实现。不得将历史处理过的图像缓存为部署输入。

## 数值依据与实现

Pillow 本机安装包的 [Image.py 与原生扩展哈希](../results/fastpixels/environment.json) 固定实测基准。未下载或复制外部源码。基准为 `image.resize((side,side), Image.Resampling.BICUBIC)`，完整图、无额外预缩放。独立实现的权重生成见 [coeff.py](coeff.py)，定点设备内核见 [runtime.py](runtime.py)。

对输出索引 i，以 (i+0.5)×1024/side 作为输入坐标中心。截取两侧各 2×1024/side 像素支持，按像素中心对三次卷积核求值，核参数 −0.5。只对图内的有效项归一化，每项乘 2²² 并按符号取最近整数，半单位向远离零方向取整。横向与纵向分别由独立 CUDA 内核执行，每轴累加从 2²¹ 开始，算术右移 22 位后截断到 [0,255]，横向产生 uint8 中间图。每个尺寸预先检验权重绝对值和乘以 255 并加偏置仍在有符号 32 位范围内。以上为在当前安装版本实测通过的实现，未假定所有图形库和输入都等价。

## 重建

[probe.py](probe.py) 为人工图和小批交叉验证，[check.py](check.py) 单独检验六品开发图像，[bench.py](bench.py) 对比三种完整请求，[components.py](components.py) 拆解各操作，[audit.py](audit.py) 后验核对时序。CPU 单测与重建既有表格从实验根目录执行。

```bash
PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" ~/vtc-envs/fourier-llava/env/bin/python -B -m unittest fastpixels.test_cpu
PYTHONPATH="$PWD" python3 -B fastpixels/export.py
```
