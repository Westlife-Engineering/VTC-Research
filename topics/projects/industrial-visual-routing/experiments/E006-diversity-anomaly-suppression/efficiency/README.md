# E006 · Efficiency　在线视觉路由效率补测

[实验计划](PLAN.md) · [E006 入口](../README.md) · [E004 计时依据](../../E004-deployment-cost/MEASUREMENT.md) · [E006 路由方法](../extension/REPORT.md) · [课题状态](../../../STATUS.md)

在 Qwen2.5-VL-7B 单图缺陷报警中，分别测量 P24b、P53-72463、P61-36231 和 P61-160510。每种策略只给语言模型 192 行，每组都在同一张卡上重测完整 576 行。主指标是从内存图像到 Yes/No 分数可用的加速比，同时核查正常库检索、选点和双轨计算是否抵消语言侧收益。

当前为 Tier 2 计划，尚未执行。获得 Tier 3 授权后沿用 gpu41 原工作树 `~/VTC-Research-routing-E006`，新增内容归入 `efficiency/`，原始运行证据单独保存在 `.tmp/e006/efficiency/`。
