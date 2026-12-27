# 672 方图的选窗续算

环境沿用 [T03](../kernels/README.md)。单件 Qwen2.5-VL-3B-Instruct，推理模式，锁定原始权重与 Transformers 4.51.3。使用 672 时 36 个完整窗大小相同，均含 16 个合并格、64 个 patch。保留旋转位置，拼回原图时用原栅格位置，不向语言模型喂入不同深度的混合特征。第 24 块要求全局注意力，此接口拒绝推进到该层。

```python
import torch
from kernels import packed
from windows.check import bank_for
from windows.halo import mixed, ranked, unpack
from windows.local import lattice, local, verify
from windows.runtime import block_bank

# e 为 Engine，refs 为八参考，fit 是当前产品 L02 记录的 scales 项
with torch.inference_mode():
    banks = bank_for(e, refs, 672, layers=(16, 23))
    early, late = [block_bank(banks[i]) for i in (16, 23)]
    del banks

    st = packed.start(e, rgb, 672, check=True)
    packed.advance(e, st, 16)
    verify(e, st, lattice(e.device))
    first = early.lookup(st.x)
    keep = ranked(first, 9)
    x = local(e, st, keep, taps=(23,))[23]
    after = late.lookup(x, keep)
    heat = unpack(mixed(first, after, fit["16"], fit["23"], keep), st)
    score = float(heat.topk(6).values.mean())
```

- `keep` 是一维 long CUDA 窗号，从 0 起。以第 16 块最高两格均值选窗口，同分先取行优先窗号，执行前按原窗序排序。`local` 读取第 16 块游标，不改变其内容。返回值按指定窗、窗内格、格内 patch 顺序排列，不能用作完整栅格。
- `block_bank` 基于 [D12 BlockBank](../synth/blocked.py)。第 16 块查所有窗口，第 23 块只查所选窗口。仍需保留每层所有位置的参考，逐窗外扩相邻一格。区分 [L03 显式边界掩码](halo.py) 与 D12 越界复制。混合的是按层归一后的异常分，未选窗沿用第 16 块。fit 从统一来源的 16 件正常工件估计，仅适用于相应产品和参考库。
- [check.py](check.py) 记录真实子窗及与全算的误差，含 24 块受限注意力反例。[simulate.py](simulate.py) 与 [policies.py](policies.py) 离线预演预算、排序和控制组。[actual.py](actual.py) 物理跳过未选窗口并记录预测，[actual_score.py](actual_score.py) 再作质量与定位复核。
- [runtime.py](runtime.py) 单独运行计时和算子检查。[small.py](small.py) 为较小输入直接计算第 23 块。运行命令与快照见[登记索引](../results/windows/runs.md)。CPU 测试在实验根目录运行 `PYTHONPATH="$HOME/vtc-envs/e008-train/site:$PWD" OMP_NUM_THREADS=1 ~/vtc-envs/fourier-llava/env/bin/python -B -m unittest windows.test_local`。
- [fulltime.py](fulltime.py) 对全部开发件以产品为单位重跑时序。[verify_time.py](verify_time.py) 逐件核验并汇总配对差。[small_score.py](small_score.py) 用实测时间选定的尺度比较开发分数。[probe.py](probe.py) 是纯事后读出交换。以上都不涉及校准或留出。
- 从实验目录执行 `python3 -B -m windows.export` 读取 [index.txt](../results/windows/index.txt) 所列 Run，核对登记摘要和相关产物哈希并重建报告表。仓外逐件产物以登记路径为准。

## 跨第 16 块的先导

[early.py](early.py) 先完成整张 672 图的第 8 块，按上面的热度规则选 9 窗，以 `advance(e, x, rot, 8, 15)` 和 `advance(e, x, rot, 16, 23)` 执行两段局部块。第 16 块选中位置作查询。完整上下文版本用全图第 15 块产生全部键值，因此 9–15 必须全算。用第 8 块加平均增量替代未选位置、或直接截断键值，均是近似版本。代码不会将其标成原地图同值。

- [early_score.py](early_score.py) 分开审核首次选窗、特征差和检测影响。[etime.py](etime.py) 与 [match.py](match.py) 做时间对照。[match_score.py](match_score.py) 专门比较 560 方图。
- [ablate.py](ablate.py) 固定计算预算，改变参考增量的位置与来源，另改选窗规则。[ablate_score.py](ablate_score.py) 保存增量基线阈值和各自重新拟合阈值下的反事实读数。
- [kv.py](kv.py) 分解投影与注意力，支持预投影静态正常键值、分窗平均和权重修正后的压缩。[kvcheck.py](kvcheck.py) 保持查询与所选块不变，检查改变未选键和值的效果。
- [kvtime.py](kvtime.py) 每次只执行一种可在线获得的第 16 块近似。[kvpair.py](kvpair.py) 对齐静态缓存与实时投影、重复均值与带权压缩的逐件差异。详见 [L08–14](../results/windows/EARLY.md)。
- [allocation.py](allocation.py) 的 `decide` 读取第 8 块的最高六格均值、所选 9 窗以外的最大格分和训练正常件分位数，返回 0 早退、1 算 9 窗、2 全图至 23。对分散复查结果截断到 1 即双条件早退。固定臂不使用分支选择。每条路径的最终图分减去对应拟合最大值再除以对应四分位距，严格大于零报警。该层间比较只适用于相同产品和层配置。
- [allocation_score.py](allocation_score.py)、[union.py](union.py) 和 [low.py](low.py) 分析 L15、L17、L18。[adaptive.py](adaptive.py) 在线从 RGB 重建每个读数，只有同品同配额打乱对照使用离线动作。[adaptive_verify.py](adaptive_verify.py) 校验所有请求以及动作、信号、时间和质检原表。参见[逐图预算报告](../results/windows/BUDGET.md)。
- [refit.py](refit.py) 对 16 件拟合正常件做有放回重抽，先对每层每个互斥区域保留 6 个最高格，按重抽尺度混合后取总体最高 6 格。[deletion.py](deletion.py) 在原始格图上逐一删除单件拟合正常件并从头计算层量纲与阈值。
