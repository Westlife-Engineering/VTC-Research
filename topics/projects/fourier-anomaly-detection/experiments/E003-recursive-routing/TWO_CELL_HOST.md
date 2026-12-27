# U20 · 两格补查的主机端余弦检索

[D20 预设](records/D20.md) · [两格及 patch 选择](two_cell.py) · [Python 接口](two_cell_host.py) · [AVX2 内核](two_cell_host.cpp) · [CPU 合成测试](test_two_cell_host.py)

## 接口与边界

```python
import two_cell_host as host

library_path = host.native()._name
threads = host.thread_count()
scores = host.maxima(query, raw)
```

一次调用只处理一层。两个参数都是连续 CPU `torch.bfloat16` 二维张量，列数为 1280。查询为 2 或 8 行，分别对应两个格的单 patch 或所有四个 patch。raw 是需要补查的全部参考行，允许任意正行数。常规 32 张产品先查 8 张后余 55296 行，12 张产品余 9216 行。调用方指定查询行的顺序，结果按相同顺序返回一维 `np.float32` 数组。

每个值为该查询行对本层补集所有参考行的最大余弦相似度，保留负值以及舍入后略大于 1 的结果。内核不选格，不读取前缀、标签或统计，不夹紧、不跨 patch 归约，也不判高低侧。调用方须将每个实际补查的 patch 与同一位置的前缀结果合并，并按数值保护规则决定是否仍需完整补查。只查每格一个 patch 时，其完整最近距离只能给出该格四个距离最大值的下界。

输入数据在函数返回前应保持不变。拒绝错误设备、类型、维数、空库、逻辑负视图和不连续行。遇到非有限值或 FP32 平方范数溢出时抛出 ValueError，不向调用方返回部分结果。线程配置或启动失败会报错。动态库只在首次调用 native 时装载，运行时不自动构建。

## 运算和资源

以下实现说明为 workspace-inference。目标为支持 AVX2 和 FMA 的 Linux x86-64 主机。BF16 通过扩展高 16 位精确转换为 FP32。每个范数平方与点积都用 8 个 FP32 通道各自按出现顺序执行 160 次向量 FMA，随后作 3 层二叉加法归约。设 L(x) 为平方和开方后与 FP32 的 1e−8 取较大值。查询先逐元素除以 L(q)，再计算其与原始参考行 r 的点积，最后将点积除以 L(r)。全零行由同一分母下限处理。

2 行查询时交错处理两个参考行，尾部单独处理剩余一行。8 行查询时同一个参考向量供八个查询共用。每个参考行都只需一遍展开，同时累加该行平方和与全部点积。只保留归一化查询和线程内最大值。最多 8 × 1280 × 4 即 40960 字节的查询缓冲位于调用线程栈上，原 BF16 参考库无需另存为整库 FP32 或缓存逐行范数。以上数字不含线程栈、寄存器和分配器开销。

线程总数为调用线程 CPU 亲和性大小与 8 中的较小者，包含调用线程本身。参考行按连续区间切分，局部最大值从负无穷开始。临时 pthread 工作线程继承亲和性，调用结束前全部 join，最后汇总局部最大值。没有持久工作线程或 OpenMP 参数调整。每层的线程创建和回收也应计入真实在线时间。

按输入张量尺寸估计，24 张图的单层补集至少读取 141557760 字节，4 张图至少读取 23592960 字节。若查询从设备回传，2 行和 8 行的单层 BF16 载荷分别为 5120 和 20480 字节。三层调用要分别记账。若随后还需 GPU 补齐，实际上传量另计。主机读取量和回传量均不能直接推算节时。

## 数值范围

主机在点积后才除以参考范数。原始 GPU 检索先逐行归一化，再做矩阵乘法。两者的舍入顺序、向量归约和非正规数处理均可能不同。合成测试容差只用于检测实现异常，不能用作部署安全界，亦不能将上层 1e−10 判别带直接当作两条计算路径间的误差界。上线需独立处理余量和回退，并在相同输入下核对真实门值及分支。

## 构建与检查

在 E003 目录显式构建。构建函数本身申请 timing 共享锁，在运行目录 build 下临时链接，首次原子发布到 `$R/build/two_cell_host_v1.so`。重复构建只核验已有二进制哈希，遇到差异会保留已有文件并停止。编译选项见 [FLAGS](two_cell_host.py)，禁用 fast-math 和隐式浮点收缩，向量内积明确使用 FMA 指令。

```bash
source env.sh
taskset -c 52-55 "$PY" -B two_cell_host.py --build
taskset -c 52-55 "$PY" -B - <<'PY'
from control import lock, sha
with lock("timing", shared=True):
    import unittest, test_two_cell_host, two_cell_host as h
    for name in ("two_cell_host.cpp","two_cell_host.py","test_two_cell_host.py",h.SO):
        print(name, sha(name), flush=True)
    print("threads",h.thread_count(),flush=True)
    unittest.main(module=test_two_cell_host,verbosity=2)
PY
```

2026-12-26，gpu41，local-measurement。限定 52–55 核实际使用 4 个线程。6 项合成测试通过，重复构建的动态库逐字节一致。以原始 BF16 值转 FP64 后逐行归一化、分块点积为独立对照，合成用例的绝对差均在 2e−6 内。覆盖完整 55296 行、各查询命中不同参考、负分、尾行、全零与近零、未夹紧的高值、非对齐地址、错误输入和进程线程设置不变。未测试 8 线程情形，未读取真实样本或库，未做 GPU 对照、门等价检验或正式计时。终端直接输出，未另存日志。

| 文件 | SHA-256 |
|---|---|
| two_cell_host.cpp | `b4a69ce09ef28fe9a0b1ebb328570771d6f2102312b6416575c9a503dd3911b9` |
| two_cell_host.py | `8518830b31aae2a5d47232ccd16bbc34f794f4f576673fea241e0da19b9d6163` |
| test_two_cell_host.py | `c59c0fa033dd81426813f377af90016164e6672be0fb9204b22593095a642955` |
| two_cell_host_v1.so | `604182ea5258d814b515f1a8b0b9d7617602282466b13620d4eb61874d9a4cde` |
