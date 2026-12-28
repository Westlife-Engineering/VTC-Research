# Z8　能否把独立定位器的方向写进待检视觉token

2026-12-28 · gpu41 · Tier 3，开发诊断。由 [Z4 的空间编辑结果](COORDINATE-EDIT-AUDIT.md)和 [W2 的可靠性对照](RELIABILITY-AUDIT.md)合流。[文献线索](../../../literature/position-cue.md)只支持这种干预值得试。此处的可否证预期是，沿经验位置方向写入提示，模型对目标象限的相对偏好会增强。若仅改变报警，或同样位移的其他方向效果相近，位置传递的解释会削弱。实际回答、提示方向和真实象限分别核查。

## 在看到回答之前固定

- [四个作业](../configs/z8.json)重放 A2-original-192，wide 16 与 64 分开，参考均为 16 个视觉token，448²，dev1、dev2 原序各 192 件，每件四问。冻结权重、所选位置、次序和位置编码。用训练侧拟合的 W1 shape_q 头在编辑前计算偏好。不输入开发真值、缺陷掩码或文本答案。
- [实现](../lt/coordinate_cue.py)将四项去均值并标准化到范数 2，左上至右下各取有向坐标 (±1, ±1)，加权和除以 4√2，二维位移的范数上界为 1/√2。投影去掉了对角分量，不能以四项原首选替代二维首选。每个待检视觉token 共享同一提示，实际球面位移按自身特征计算，恢复范数再转 BF16。
- identity 原样重放，read 沿线性探针的读出方向改坐标，matched 在探针的零空间作等距离对照。both 沿经验位置斜率并校正读数，kernel 保留等距离的零空间方向，random 是距离匹配的随机对照。reverse 在同一球面上反转 kernel 的切向分量，grid 用该视觉token 的原生坐标给方向。零空间仅对这里冻结的探针成立。不同位移尺度分开比。
- 主看 kernel 相对 random 和 reverse 的真实定位及错误提示跟随，同时报告 identity、grid、both、read 与 matched。对可见件并列实际定位、去掉空选项后唯一首选、偏好分差与救丢，对阴性分列正常与当前机位不可见。以工件配对，额外检查产品间差异。方向错误样本分为 direct_wrong 和 axis_wrong，分母分别计算。详见[审计与预检](COORDINATE-CUE-AUDIT.md)。

## 执行检查

local-measurement。初版 reverse 将输入位移取负后重算球面弦长，未满足配对等距，见 `$LT_ROOT/logs/z8-unit1.log`。改用正向弦长并反射切向量后，256 个布局上最大读数、范数、剂量误差分别为 0.002264、0.001106、0.000579 以内，三个测试通过，见 `$LT_ROOT/logs/z8-unit2.log`。独立审计覆盖 6,144 项实际编辑的 CPU 复算。两套测试的覆盖不同。此时 GPU 回答尚未评估。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LT_TEST_Z8=1 timeout 280 taskset -c 20-23 "$LT_PY" -B -m unittest discover -s tests -p test_coordinate_cue.py -v
```
