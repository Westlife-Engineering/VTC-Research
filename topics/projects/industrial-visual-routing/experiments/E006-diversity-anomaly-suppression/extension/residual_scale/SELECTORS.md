# P25 残差多样性 λ 选择器

P25 固定交叉实验的 \(D=\text{res}\)、\(A=\text{base}\)。\(D\) 使用 merger 的十近邻残差方向，每步按原多样性分数的候选分布做秩映射。\(A\) 使用原始 FP32 异常分数 \(a_0\)。原选择器仍决定初始步、余弦距离更新、平分时的原栅格 ID、3×3 覆盖和覆盖秩映射。入口沿用 [cross_routes.py](../cross_routes.py) 和 [cross_routes.cpp](../cross_routes.cpp) 的 576 格、192 步内核。

## 臂与见证

| 新臂 | 抑制 | 覆盖 |
| --- | --- | --- |
| RS000，\(\lambda=0\) | `off` | `base` |
| RS001–RS014 | `off` | `base` |
| RS015–RS028 | `fixed`，\(\beta=0.1\) | `base` |
| RS029–RS042 | `linear`，末步 \(\beta=0.2\) | `base` |
| RS043–RS056 | `fixed`，\(\beta=0.1\) | `rank` |
| RS057–RS070 | `linear`，末步 \(\beta=0.2\) | `rank` |

每组正值依次是 \(1/256, 1/16, 1/4, 1/2, 1, 1.5, 3, 6, 12, 16, 32, 128, 1024, 16384\)。以 [design.py](../design.py) 的 `STATES` 为组序。15 个旧格直接使用 `design.CELLS` 对应 \(\lambda=2,4,8\) 的原名和原顺序，仅作为选序见证。[`inventory()`](rs_routes.py) 返回规格和显式顺序，供协议签收。

## 几何、复算与选序

- `geometry(x, bank, indices, a0)` 接收同设备的 FP32 单位 query、FP32 单位 normal bank、`(576, 1024)` 的 int64 近邻顺序和 `(576,)` 的 FP32 \(a_0\)。近邻输入来自 [features6.stable_neighbors](../../features6.py)。设备端使用 FP32 生成原始 Gram 与十近邻 D1 残差 Gram，保持矩阵各方向的原始值。D1 残差范数低于原协议阈值时回退到原方向。
- 两张 Gram 与 \(a_0\) 各有一份原始小端 FP32 字节的 SHA-256。精确到位对称时保存下三角，其余矩阵保留全部条目。传输包以字节重排、zlib 和 base64 无损编码。整份 JSON 回执的 SHA-256 覆盖所有矩阵包、生成后端、残差回退格数和 `top1024`。`top1024` 沿用原扩展的行优先小端 int32 字节哈希。
- `verify_geometry(evidence, x, bank, indices, a0)` 在输入设备上复算并检查三个数组的位级 SHA-256、回退格数和近邻哈希。CPU 接收者用 `decode_geometry(evidence)` 核对完整回执、无损解码并验证原始字节，再用 `choose(evidence)` 运行已有 C++ 内核。重放键顺序是 `ARMS + ANCHORS`，每个值对应一个长度 192 的 int64 选序及原交叉诊断。

## CPU 合成复算

在 E006 目录执行以下命令。测试按原 `cross_routes.select` 逐臂核对 86 个选序和诊断，并检查回执、残差回退以及对称与全矩阵编码。

```bash
source ./runtime.sh
export PYTHONPATH="$E6/extension:$PYTHONPATH"
"$PY" -B -m unittest -v extension.residual_scale.test_rs_routes
```
