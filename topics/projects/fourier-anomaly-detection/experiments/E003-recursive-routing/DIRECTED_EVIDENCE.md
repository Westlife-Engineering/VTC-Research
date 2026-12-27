# 第四层末位置的单键删除证据

[directed_evidence.py](directed_evidence.py) 给 576 个原视觉行各两个 FP32 量。输入是完整图像提示在语言模型第四层的实际状态。该层尚未删行，37 个文字及特殊符号行均保留。末位置指生成首个答案词之前的最后一个提示位置。这里的分数只度量本层一个注意力读出的局部变化。

## 公式和反事实边界

令 w 为 lm_head 的 Yes 行 9454 减 No 行 2753。令 W 为第四层注意力的输出投影。一次计算 u = Wᵀw，按查询头分为 uₕ。对末位置的查询头 h，令 b(h) = floor(h/7)。K、V 来自该头所属的 KV 组。记

    a_hi = softmax_i( q_h · k_b(h),i / √128 )
    z_hi = u_h · v_b(h),i
    m_h  = Σ_j a_hj z_hj
    mass_i   = Σ_h a_hi
    signed_i = Σ_h a_hi (z_hi − m_h) / (1 − a_hi)

归一化含全部 613 个可见位置，最后才按 qpos 提取 576 项。各头总权重为 1，所以视觉行 mass 之和通常小于 28。移除键 i 后，该头的加权投影为 `(m_h − a_hi z_hi)/(1 − a_hi)`。原值减去移除后的值即上式。正号代表原注意力输出在 w 方向上的投影更高。此方向取自原词表权重，未拟合分数或使用产品和标签。

这是固定当前 Q、K、V，屏蔽单键后对其余键重新归一化的实数恒等式。保留整条残差流时，其中直接相加的固定部分相消。它没有模拟本层后续 RMSNorm 和 MLP、后 24 层、最终归一化或词表读出。真实续算删行发生在第四层完成之后，文字已经读过全图。多键的影响也不等于单键影响之和。正向排序能否提高检出、是否优于负向或无符号对照，须靠真实续算验证。

## 接入

```python
import directed_evidence as de

# 同一个冻结模型只准备一次
refs = de.prepare(host)

# 每图一次。x0、pos、mask 为完整提示，cache 为空，check 仅小批开启
with de.capture(host) as tap:
    h4 = masked_forward(host.q, host.lm, x0, pos, mask, cache, 0, 4)
fields, info = de.estimate(host, refs, tap.x, pos, qpos, audit=check, captured=tap)
del tap
```

- `refs` 为同设备 FP32 [28,128]。每次换模型或参数需重建。配置和前向约定见 [E003 frontend.score](frontend.py)、[Host](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py) 和 [masked_forward](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/vision.py)。
- `tap.x` 是 `host.lm.layers[3]` 在 input_layernorm **之前**的 BF16 残差流 [1,613,3584]。`pos` 为 int64 [3,1,613]，`qpos` 为光栅顺序的 int64 [576] 物理序号。它们与 refs 在同一设备。固定 B1、评估模式、无填充、无旧上下文、完整因果末行、TF32 关闭。生产侧应先验明该提示和掩码，常规 GPU 路径只作元数据检查，避免额外同步。
- 钩子只包住一次经过第四层的前向，不改模型输出和全局函数，退出或异常时注销。单模型实例不允许并发捕获。框外先取分再释放 tap。层间继续、KV 长度、原序与坐标、同分选择由调用者负责。
- 没有钩子时可用 `de.estimate(host, refs, x, pos, qpos, audit=check)`。此时从同一层输入重新做原 RMSNorm 和完整长度 Q/K/V 投影，并重建旋转嵌入。保留原 GEMM 形状，避免单行投影的内核差异。此路径的额外成本必须单独计算。
- 返回 `fields["signed"]`、`fields["mass"]`，均为 [576] FP32 张量。info 固定含 layer、heads、kv_heads、tokens、visual、captured、audited。审计另含 masked_rows 与 max_projection_error、max_alpha_error、max_mass_error、max_signed_error，捕获模式再有 max_context_error。全量选序以实际 FP32 结果为准，FP64 只作误差核验。

## 数值与审计

静态核对本地 Transformers 4.49.0 的 `models/qwen2_5_vl/modeling_qwen2_5_vl.py`，相关符号为 `Qwen2_5_VLDecoderLayer.forward`、`Qwen2_5_VLSdpaAttention.forward`、`apply_multimodal_rotary_pos_emb` 和 `repeat_kv`。Q、K、V 投影均含偏置，输出投影无偏置。Q 和 K 在 BF16 下依模型给出的三个 section 宽度成对展开，从时、高、宽三轴依次取旋转系数。仅需 Q 的末行，K 与 V 保留每组全序列。每组七个查询头共享一份 KV。将点积和加权计算升为 FP32，保留原 SDPA 并独立展开其末位置。该展开与融合 SDPA 的舍入可能不同。

每头把最大 logit 对应的 z 从全行减去，保持实数差不变，也让同值行的响应严格为零。对该最大项显式屏蔽后另做一次 softmax，以 `a_top × (z_top − mean_others)` 计算，避免 a_top 舍入为 1。其余概率至多 1/2。均不设分母下限。

小批 `audit=True` 复查实际捕获的 Q/K/V 与位置系数，分别要求和直接重算逐位相等。完整 HF 旋转后逐位核末 Q、全 K、V。另以 FP64 重投影核 refs，绝对和相对容差为 2×10⁻⁶ 与 10⁻⁴。CPU 对每头各删 576 次单键，独立取 softmax 并计算投影差。可单独调用 `reference(q,k,v,refs,indices)`，输入依次为旋转后的末 Q [28,128]、旋转后 K 与原 V 各 [4,613,128]、方向、待删键物理序号，输出为两个 NumPy FP64 数组组成的字典。

审计警戒值预先固定。各头权重和逐格 mass 的最大绝对差分别不超过 2×10⁻⁴、10⁻³。signed 的最大绝对差不超过 `2e-4 × max(1, Σ_h max_i |z_hi|)`。另将真实 o_proj 输入的末行与 FP64 注意力上下文比较，最大绝对误差不超过 `0.05 × max(1e-6, max|V|)`。这些是检出实现错误的数值检查，未在真实模型上验证，也不担保近同分排名。

## 成本与静态测试

按形状估算，常驻 refs 为 14,336 字节，一次准备需 3,584² 个乘加。捕获模式复用完整前向的原投影，额外两个分组矩阵乘法共 `2 × 613 × 3584` 个乘加，另付旋转、两次单行 softmax、逐项运算、钩子和临时张量的成本。没有请求全注意力矩阵。审计会重投影、复制实际张量到主机并显式计算全部删除，不能纳入生产路径。完整前后段、选行、传输、同步及真实延迟须另计。

[合成测试](test_directed_evidence.py) 用随机小矩阵直接移除键、输出投影再读 w，验证分组、符号、文字影响和饱和概率。另用随机初始化的小型 HF 解码层检查三轴旋转、捕获不改输出、两条路径一致、掩码和异常清理。无权重或样本读取。CPU 合成五项通过，见 `$R/logs/directed-01.log`。连同 [分段测试](test_directed_model.py)共十项通过，见 `$R/logs/directed-02.log`。
