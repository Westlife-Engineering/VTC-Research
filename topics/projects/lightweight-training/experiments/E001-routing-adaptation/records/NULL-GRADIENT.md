# A10 · 分开空项判别与具体属性的候选梯度

2026-12-28 · gpu41 · Tier 3。沿用 [PLAN](../PLAN.md) 和 [原始预热](FIT-TRAINING.md)。[训练配置](../configs/a10-train.json) · [代理梯度与验收](../lt/null_gradient.py) · [CPU 检查](../tests/test_null_gradient.py)。

## 训练改动（workspace-inference）

沿用 [F1 分解](OBJECTIVES.md) 和 [A6g 记号](FIT-NULL.md)。类型和位置题各自有一个空项，按菜单中的语义 ID 定位。真值非空记为 \(z=1\)，正常件与当前视角不可见件均取 0。令 \(p\) 为所有具体项的总概率，\(q\) 为具体项内部的 softmax，\(C\) 为具体项数，\(u_j=1/C\)。在具体项上的真值指示向量为 \(e_y\)，阴性时全零。单题交叉熵的空项与具体项梯度分别为

\[
g_0=-(p-z),\qquad g=(p-z)q+z(q-e_y).
\]

只在指定样本上把具体项的第一项改为 \((p-z)u\)。对每个具体项施加相同的空项判别梯度，可保留该部分的总和，去掉其直接改变具体项间分差的作用。条件项与可见性单问均保留原梯度。各题共享 Adapter，单题梯度的约束不保证训练后分差、误报或参数更新幅度不变。

| 模式 | 调整哪些属性题 | 调整后的整道题梯度再乘 |
|---|---|---|
| negative | 阴性 | 1 |
| positive | 可见 | 1 |
| both | 全部 | 1 |
| matched_negative | 阴性 | \(\sqrt{(1+\sum_j q_j^2)/(1+1/C)}\)，包含空项 |

阴性原梯度平方范数为 \(p^2(1+\sum_j q_j^2)\)，均分后变成 \(p^2(1+1/C)\)。当具体项分布不均，negative 会同时改变方向与强度。matched_negative 逐题匹配原候选梯度的 L2 范数，空项梯度也随之放大。参照均为同一时刻、同一组 logits 对应的未经改动的梯度。

每道题前向保留原候选 CE。对需改动的题，额外加上 \((s-\mathrm{detach}(s))^\top\mathrm{detach}(g_{新}-g_{原})\)，其中 \(s\) 含空项。此项前向为零，反向提供**代理梯度**。日志中的 CE 仍是原 CE，不能对它做有限差分来验证代理梯度。

## 训练与证据约定

- m512 对 A2-original，t320 对 A6-original-t320。父训练登记与摘要由 [A6 训练核验](FIT-TRAINING.md) 锁定。每个臂重新初始化，seed 42、AdamW 0.0001、无权重衰减。相同的 3,072 件训练工件按原顺序各一次，逐件轮换 global、div、pool。待检 64 个视觉token，参考 16 个视觉token。每件三单问均值，每 8 件更新，384 步。在初始与 96、192、288、384 步保存权重、优化器和调度器。
- 每臂独立进程，仅在调用原 learn.train 期间替换 learn.task_ce，退出时检查恢复。候选 logits 的反向钩子只读，逐件记录题号、候选 token ID、分数及实际梯度向量至 Run 的 null_gradient.jsonl.gz。检查菜单外梯度为零。每题实际梯度含 1/24 系数，复核时乘回 24。方向用与同分数原梯度的余弦表示，任一范数为零时剔除并报告有效数。范数极小时，浮点误差也会影响余弦。
- 完成登记后用 lt.null_gradient.audit(run_id) 在 CPU 重读证据。按题目顺序与菜单复算 CE、梯度、方向、范数及变化量。单题 CE 绝对误差须小于 2×10⁻⁵，单项梯度小于 10⁻⁶，匹配范数误差小于 2×10⁻⁶。按训练清单、视觉特征摘要、槽位与文本长度核对输入，按父组核对初值与首批 CE。复算逐步 CE 和梯度日志，并以检查点 Adam 二阶矩交叉核验全部参数和上、下投影权重的累计梯度平方。

## CPU 验证（local-measurement）

2026-12-28 07:42 UTC，gpu41 CPU 52–55，0 GPU·h。工作树 HEAD 为 `67c791f3f5a24d0a0986d26682d841d947ef2040`，源码未提交。以下命令在实验目录运行，重跑需换新 UUID。

```bash
source env.sh
export CUDA_VISIBLE_DEVICES='' TMPDIR="$LT_ROOT/tmp"
dir="$LT_ROOT/scores/null-gradient-ed3cf580-72e3-4b3c-8afc-ffdf868e969e"
mkdir "$dir"
taskset -c 52-55 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1440 "$LT_PY" -B -m unittest discover -s tests -p test_null_gradient.py -v 2>&1 | tee "$dir/tests.log"
taskset -c 52-55 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 1440 "$LT_PY" -B tests/test_null_gradient.py "$dir" 2>&1 | tee "$dir/exercise.log"
```

五项单测通过，包括随机双精度恒等式、阴性强度反例、极端分差与均匀分数、非法输入拒绝、异常与正常返回后补丁恢复。四种模式各使用训练清单全部 3,072 件的三问菜单，输入同一组随机 FP32 分数。前向 CE 全部逐题完全一致，单项梯度对 FP64 独立重建的最大绝对误差为 2.25×10⁻⁷ 以内。按表中顺序分别作用于 3,072、3,072、6,144、3,072 道属性题。八个配置均通过静态预检。CPU 合成检查不涉及真实推理或效果评测。

目录内 summary.json SHA-256 为 `c648ab3e1d9f363748e4c7afc65d1fdcf7e00d3759a846666815e22bea0f654a`，内含源码和四份合成记录摘要。实际训练另行验收。
