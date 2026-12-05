# Fourier-LLaVA 五臂结果

设备放置：turing-pair。速度比以本表 Vanilla 为基准。

校准十格最大绝对偏差 2.66 个百分点。
scienceqa_img / vanilla 偏差 +2.66 pp，按授权列为未对齐。

| 臂 | OCRBench 原生总分 / 1000 | DocVQA ANLS ×100 | 16-token 端到端加速 |
|---|---:|---:|---:|
| vanilla | 314 | 21.45 | 1.00× |
| f144 | 293 | 17.39 | 1.38× |
| f256 | 308 | 19.58 | 1.10× |
| f64 | 280 | 15.06 | 1.19× |
| f36 | 266 | 13.51 | 1.49× |

原始运行目录：/home/zengzx/vtc-runs/fourier-llava/five-arm-turing-pair-v2。分段与干净时间的残差见 efficiency.csv，算子覆盖告警见 counts.csv。
