# ME · LLaVA-1.5 的同图干预

[结果](../results/binding/REPORT.md) · [登记与命令](../results/otherfamily/RUNS.md) · [原生重放核对](../results/overview/ME03-checks.csv)

[assets.py](assets.py) 以本机[先前权重锁](../../../../fourier-backbone-landscape/experiments/E002-llava-fourier-budget-sweep/weights.lock.json)和文件摘要复核 [LLaVA 上游](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd)、[语言和投影权重](https://huggingface.co/liuhaotian/llava-v1.5-7b/tree/4481d270cc22fd5c4d1bb5df129622006ccd9234)、[CLIP](https://huggingface.co/openai/clip-vit-large-patch14-336/tree/ce19dc912ca5cd21c8a653c79e251e808ccabcd1)。进入独立进程后移除 Qwen 的 site 覆盖，在既有 transformers 4.40.2 环境执行，保存实际 freeze 与加载状态。两张 2080 Ti，FP16，保留原生前向。首次脚本名遮蔽 llava 包，已改名并保留失败记录。

[replay.py](replay.py) 的 Native 在原应用消息模板和词表下重建视觉嵌入，核单问全量前向与原生输入逐值相等，再对批读作误差记录。相同编辑 RGB 先制为 392²，CLIP 原生方形输入 336²，投影后 24×24。以 4×4 格包围每处，共保留 32 个对应行与 112 个背景行。均值按 2×2 取原左上位置。默认保留完整序列中原位置编号，compact 变体在删除后重编视觉和后续文字的位置。内容、编号、次序交换与[色形协议](../binding/README.md)对应。

ME03 第一版使用了当前 Python 3.10 不支持的解包下标。修订后误把 clean 当作底图字节摘要。MB02 和 ME02 的这个字段实际保存各自模型的投影张量摘要，改成在模型与底图内核恒定，再比较跨架构的已编辑 RGB。MB04 类运行的 clean 则为底图字节摘要。最终[交叉登记](../results/runs/20261227T064036Z-gpu39-187bd18763be4c2187b6d6b5308ebc1c.json)核 96 个渲染输入 × 2 个 Qwen 版本与 LLaVA 编辑字节一致。MB04、MB04b 共 288 + 192 个重复对照臂与 MB02 逐项相同。比较范围为同一几何干预在各管线内的变化，模型参数量、视觉行数及图像输入大小均未拉平。
