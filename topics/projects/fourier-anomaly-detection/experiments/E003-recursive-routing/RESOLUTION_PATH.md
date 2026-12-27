# R122　查询网格与典型参考行分开计量

[预设](records/R122.md) · [选择入口](resolution_path.py) · [合成测试](test_resolution_path.py) · [建库](resolution_bank.py)

## 请求边界

`resolution_path.route(p, raw, cut, specs, *, inspect=False)` 返回 `(results, info)`。每次新建一个 [Deferred](binary_gate.py)，没有预计算查询入口。模型、原图、支持身份、参考文件签名、截断的对应关系和最终读出由调用方核验。

- p 来自本次 [frontend.prepare](frontend.py) 调用。只要包含 auto，就在同一次视觉前向采集 8、16、24 层以及 merger。只有固定动作时可不取中层。调用方保留 p，选择器不改写其中的块或位置。查询网格为 22×22 或 24×24。
- raw 是按产品预载的主机 BF16 连续张量字典。GPU 请求必须使用锁页内存。merger 宽 3,584，layer8、layer16、layer24 各宽 1,280。每张参考每格各一行，中层使用该格的原始典型行。单独调用固定动作时只需 merger。完整网格校验不能代替外层的产品、支持数量、格序与原始 SHA 校验。
- cut 为产品的 FP64 最高两格之和截断。新 616 库用建库产物 cut。原 672 库用 [R69](simple_medoid.py) 的原值，等于 G66 的 UEN MAD 截断除以 8。616 查询配 672 库时仍用这个 672 截断，不按格数或边长重标。
- specs 以臂名为键，值为二元组 (policy, k)，k 可取 192 或 161。auto 运行完整门，L、H 分别固定 LF、UB，A 稳定取距离最大的 k 格。暂未启用 U。每个返回项为 `(order, trace)`。order 是 np.int64 一维原格号，按决策优先级排列。送入语言模型前须按原格号升序整理，可用 [route_arms.canonical](route_arms.py)。不允许对 192 项按格号排序后再截取前 161 项。

## 计算与证据

原 [Host.prepare 与 compact](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/ivt/model.py) 动态计算位置和保留行。616² 对应处理器网格 [[1,44,44]]、1,936 个 patch、484 个 merger 格、37 个非查询行。672² 为 [[1,48,48]]、2,304 个 patch、576 个格和相同文本。沿用 [frontend.score](frontend.py) 的全位置投影。原 audit_preparation 的网格断言仅适用 672。616 的原输入需另与同图 V00 核验。

1. merger 检索保留原 2,048 行分块和 FP32 单位化。门请求用 [原窗口逆映射](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/router.py) 还原每格四个 patch，再调用 [patch_scores](../../../industrial-visual-routing/experiments/E007-native-resolution-routing/e007/features.py)。两种查询尺寸在默认分块下都按最多 4,608 行处理原始 BF16 参考。各 patch 取所有参考行中最小余弦距离，同格取最大值。查询格数不限制检索的参考行数。
2. 每格将 merger 距离转 FP64 后依次加 8、16、24 层原 FP32 距离，最高两格之和达到原截断即走 H。额外见证中的峰值按值降序，平局按原始格号升序。两条动作沿用 [native.select](../../../efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/native.py) 的动态网格与固定扣分系数。LF 使用原十邻居残差 Gram，UB 只用原 Gram。只有已请求的某个动作确实走 L，联合路径才会计算邻居及残差。H 始终给原选择器传空残差。A 不独立计算 Gram，等距按原格号优先。
3. 同一请求可共享原始场及 Gram，各臂分别执行选序。trace 的 branch、action、steps、tracks、k、x、dual、local_used、residual_used、policy、bank_bytes 与同臂单独调用一致。固定 L/H 的 branch 为对应强制方向，A 为 single。auto 另存与 R69 原预测可直接比较的 signals，内部 pool、cut 均乘 8。
4. info 的 gate、pool、cut 用实际判门尺度，未乘 8。没有 auto 时 gate、pool 为空。query_cells 和 reference_rows 分列，loaded、bank_bytes、merger_bytes、middle_bytes、residual_used 表示本次联合路径。只在 inspect=True 时核窗口并写入 maps_sha、merger_sha、gram_sha、layer_sha、peak_cells、peak_values、nn_sha、residual_sha。未计算的量不补算。常规请求前三个 SHA 键为 None，不生成哈希或额外峰值排序。

设实际参考行数为 r。单臂调用 auto 的 H2D 特征字节为 2r(3584+3×1280)，固定动作只需 2r×3584。联合调用中只上传各所需张量一次。原库配缩小查询仍有 r=576n，匹配缩小库才有 r=484n，n 为参考图数。门的常驻单个 FP64 数不计入这些传输。输入、位置、选中索引以及方向和场的回传也不在该特征字节数内。CPU 合成核对用相同张量字节记账，不能据此声称存在设备传输。单臂计时须请求全新塔输出，关闭 inspect，独立完成主机上传、检索、门、选择、排序、压紧、全模型读出与同步。

## 冻结与状态

R01 共用源文件与已验原生选择器之外需纳入 resolution_path.py、test_resolution_path.py、本页、binary_gate.py、gate_replay.py 和 paired.py。672 回归依赖 R69 的源文件集合。保留 E001 的 bank、ivt，E006 的 extension/cross_routes.cpp 与 E007 的 e007/features.py 等历史代码版本。分别绑定 R69 原库、D22 典型行、G66 截断和新 616 支持的验收证据。

Tier 2 静态准备。合成测试缩小通道宽度，保留网格、窗口、预算和原生选择器，覆盖 672 旧路径、跨库直接检索、同分、单独与联合路径、残差调用、161 前缀和错误输入。测试、实图一致性、传输与时延均为 `unverified`。
