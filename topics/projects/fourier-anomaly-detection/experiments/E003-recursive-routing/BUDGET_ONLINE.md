# R123 线上预算选择

Tier 2 静态实现。代码和合成用例均未运行，尚无质量或时延结论。

## 入口

`budget_online.needs(arm)` 与 `overlap_path.needs("r94_11")` 一致。绑定 `obj = budget_online.bind(shared, arm)` 时复用 R69 已去重的主机支持张量与门槛。内部 `obj.arm` 固定为 `r94_11`，供原 `_Request` 确定上传和检索时序。`obj.policy` 保存本臂的预算规则，元数据和常驻量字段与原调度相同。

```python
p, order, info = obj.route(host, rgb, 192, inspect=False)
steps = info["steps"]
keep = canonical(order, p, steps)
answer = score(host, p, keep)
```

外层 192 仅用于协议断言。实际步数等于 `budget(arm, info["branch"])`、`len(order)` 和所用单轨的 `tracks` 值。返回的 `order` 保持贪心次序，送入 LM 前按光栅序排列。接入方需在通用预处理前分派至 `route`，用真实步数检查位置和长度。语言模型处理的总行数为该步数加 37。不能沿用外层固定 192 的选集长度断言。

| arm | L 步数 | H 步数 |
| --- | ---: | ---: |
| b109_Hnormal | 180 | 180 |
| b109_short | 72 | 72 |
| b109_H_short | 192 | 72 |
| b109_L_short | 72 | 192 |
| b109_Lnormal | 84 | 84 |

两个 normal 长度沿用 [R109 的独立正常选点](records/R109-scale.md)，所有产品共用。线上预算只取决于预定臂和当前请求的 R69 二值分派。等于门槛时走 H。固定预算同样执行分派，L 用 LF，H 用 UB。

## 数据流和验证

继承 `overlap_path._Host.route`。每次从 RGB 新建请求，依次预送三层 typical 和 merger 库，在 672² 视觉前向中提取 8、16、24 层并启动检索。主流提交 merger 检索后汇合四场。按 R69 的 UEN/MAD 原公式分派后立即确定步数，仅 L 求十邻残差。向 `native.select` 传入实际长度一次。两种动作的扣分日程固定，可与 [R109](records/R109.md) 长轨迹前缀核对。生产路径不生成额外长轨迹，不读缓存查询、历史分派、样本标识、标注或预测。

`inspect=True` 沿用原 `_inspect` 记录场、Gram、十邻与方向证据、调度和清理状态。两种模式的 `info` 均沿用 R94 字段。只减少短请求的贪心步数和后续 LM 行，塔、门、参考传输和搜索量不因预算减少。没有用前缀相等推断真实加速。

合成用例依赖 `test_overlap_path.Fixture` 和原 CPU native 选择器。覆盖两种分派下五臂的调用顺序和步数、相对原调度的完整回执、临界同分、故障清理及重试。合成流不能验证 GPU 异步执行、真实位置和读出。正式核对须另在同图检查原门、原分支的前缀、实际位置与 LM 读出。
